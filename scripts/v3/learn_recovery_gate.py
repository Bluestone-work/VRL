"""Learn once per episode whether initiating lateral recovery improves complete-route outcomes."""
from pathlib import Path
from multiprocessing import get_context
from functools import lru_cache
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_flow_recovery as rec

OUT=rec.exp.nav.OUT/'visual_recovery_gate'


@lru_cache(maxsize=1)
def fitted():
    return dict(np.load(OUT/'gate.npz'))


def predict(model, query):
    z=(np.atleast_2d(query)[:,None,:]-model['x'][None,:,:])/model['scale']
    distance=np.mean(np.minimum(z*z,9.),axis=2)
    ids=np.argsort(distance,axis=1)[:,:11]
    weights=1/(.08+np.take_along_axis(distance,ids,axis=1))
    return np.sum(weights*model['y'][ids],axis=1)/weights.sum(axis=1)


def fit(x,y):
    return dict(x=x,y=y,scale=np.maximum(x.std(axis=0),.08))


class GatedRecovery(rec.Recovery):
    def __init__(self,strength,ratio,mode):
        super().__init__(strength,ratio)
        self.mode=mode
        self.evidence=None
        self.permit=None
        self.latest=None

    def features(self,obs,moves,masks,pos,now):
        self.latest=obs
        return super().features(obs,moves,masks,pos,now)

    def observe_motion(self,pos,goal,now,stamp,valid):
        super().observe_motion(pos,goal,now,stamp,valid)
        if not self.phase:
            return
        if self.permit is None and self.latest is not None:
            o=self.latest
            delta=goal-pos
            length=np.linalg.norm(delta)
            unit=delta/max(length,1e-8)
            projected=o[13:21].reshape(2,4)
            motion=o[3:6]
            residual=motion-o[6:9]
            self.evidence=np.r_[length,np.dot(unit,self.axis),
                np.linalg.norm(delta-self.axis*np.dot(delta,self.axis)),
                np.dot(motion,unit),np.linalg.norm(motion),
                np.dot(residual,unit),np.linalg.norm(residual),
                projected.min(1),projected.max(1),projected.mean(1),
                (projected>=1.59).mean(),self.tracker.seen,np.linalg.norm(self.tracker.offset),
                now/120].astype(float).tolist()
            if self.mode=='fit':
                model=fitted()
                self.permit=bool(predict(model,self.evidence)[0]>float(model['threshold']))
            else:
                self.permit=self.mode=='on'
        if self.permit is False:
            self.phase=0


def run(j,split,mode,strength,ratio,ck):
    n=rec.exp.nav
    row,team,flow=n.random_route(j,split)
    i=int(team[-1])
    ctl=GatedRecovery(strength,ratio,mode)
    r,_,_=n.episode(row,flow,team,'dqn',12,rec.net_at(ck),n.SEED+j,
                    first_contact_ends=True,visual_features=ctl.features,on_decision=ctl.choose,visual_servo=ctl.servo)
    return dict(index=j,anatomy=row['task']['anatomy'],scene_seed=row['task']['seed'],flow=flow,
                start=row['starts'][i],target=row['targets'][i],ending=r['ending'],safe=r['safe'],
                time_s=r['time_s'],arrival_s=r['arrival_s'][i],actions=r['action_counts'][i],
                evidence=ctl.evidence,permit=ctl.permit,recovery_actions=ctl.recovery_actions)


def training(j):
    on=run(j,'train','on',.7,.5,'')
    if on['evidence'] is None:
        return None
    off=run(j,'train','off',.7,.5,'')
    assert np.allclose(on['evidence'],off['evidence'])
    return dict(index=j,anatomy=on['anatomy'],start=on['start'],target=on['target'],x=on['evidence'],
                on=on['ending'],off=off['ending'],delta_s=on['time_s']-off['time_s'])


def confirmation(job):
    return run(*job)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=['fit','confirm'],required=True)
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args();torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    with get_context('fork').Pool(args.workers) as pool:
        if args.phase=='fit':
            # Historical natural-route training timeouts are enriched. Random training
            # routes provide surveillance for harm to episodes which formerly succeeded.
            old=rec.exp.nav.read(rec.exp.nav.OUT/'dqn/episodes.jsonl')
            difficult=[r['index'] for r in old if not r['special'] and r['ending']=='timeout'][:250]
            ids=difficult+list(range(30500,30850))
            assert len(set(ids))==len(ids)
            file=OUT/'counterfactuals.jsonl'
            if not file.exists():
                data=[d for d in pool.imap(training,ids,chunksize=2) if d]
                file.write_text(''.join(json.dumps(d)+'\n' for d in data))
            data=[json.loads(v) for v in file.read_text().splitlines()]
            assert len(data)>20
            x=np.asarray([d['x'] for d in data])
            y=np.asarray([int(d['on']=='success')-int(d['off']=='success')-
                          .6*(int(d['on']=='collision')-int(d['off']=='collision'))-.04*d['delta_s']/120 for d in data])
            import hashlib
            hold=np.array([int.from_bytes(hashlib.blake2s(f"{d['anatomy']}/{d['start']}/{d['target']}".encode(),
                          digest_size=2).digest(),'big')%4==0 for d in data])
            model=fit(x[~hold],y[~hold]);pred=predict(model,x[hold])
            vals={th:float((y[hold]*(pred>th)).sum()) for th in (0.,.12,.25)}
            threshold=max(vals,key=vals.get)
            model=fit(x,y)
            np.savez(OUT/'gate.npz',threshold=threshold,**model)
            record=dict(eligible=len(ids),encounters=len(data),fit=len(y)-int(hold.sum()),validation=int(hold.sum()),
                        threshold=threshold,validation_rewards=vals,references=['always enable','always disable'],
                        test='secondary safety ablation on fixed, untouched recovery cohort; no test-based retuning')
            (OUT/'selection.json').write_text(json.dumps(record,indent=2))
            print(record,flush=True)
        else:
            s=json.loads((rec.OUT/'selection.json').read_text())
            p=json.loads((rec.OUT/'panels.json').read_text())['confirm']
            for mode in ('fit','off'):
                previous={} if mode=='fit' else {r['index']:r for r in rec.exp.nav.read(OUT/'confirm_fit.jsonl')}
                # A negative first decision locks OFF for the rest of that route.
                reused={j:dict(r,permit=False if r['evidence'] is not None else None) for j,r in previous.items() if r['permit'] is not True}
                jobs=[(r['index'],'test',mode,s['strength'],s['ratio'],s['trained']) for r in p if r['index'] not in reused]
                path=OUT/f'confirm_{mode}.jsonl'
                if path.exists():continue
                reused.update({r['index']:r for r in pool.map(confirmation,jobs,chunksize=2)})
                rows=[reused[r['index']] for r in p]
                assert all(all(r[k]==v for k,v in q.items()) for r,q in zip(rows,p))
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                print(mode,sum(r['safe'] for r in rows),sum(r['ending']=='collision' for r in rows),flush=True)
if __name__=='__main__':
    main()
