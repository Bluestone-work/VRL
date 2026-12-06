"""Paired Monte Carlo RL over episode-level drift-compensation options on top of model_3."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_camera_history as study

hist, cam, exp = study.hist, study.cam, study.exp
OUT=hist.OUT/'flow_options'
OPTIONS=[(1.,0.),(.82,.38),(1.05,.48),(1.,-.20)]
TRAIN_START=5911000
TRAIN_COUNT=384


def simulate(job):
    index,split,arm,model=job
    row,team,flow=exp.nav.random_route(index,split)
    i=int(team[-1])
    import torch
    actor=hist.load_model(str(hist.PARENT),False)
    prior=exp.Steering(cam.PRIOR)
    last=None
    drift=np.zeros(3)
    features=None
    option=0
    n=0

    def transform(obs,moves,masks,pos,goal):
        nonlocal n,features,option,last,drift
        candidates=prior.transform(obs,moves,masks,pos,goal)
        base=candidates[cam.visual_choice(obs,candidates)]
        image,state=cam.observe(obs,masks,base,prior.drift)
        with torch.inference_mode():
            correction,_=actor(torch.from_numpy(image[None]),torch.from_numpy(state[None]))
        ref=cam.limited(base+correction.numpy()[0],max(.78,np.linalg.norm(base)))
        n+=1
        if last is not None and obs[9:12].all():
            movement=pos-last[0]
            drift=.64*drift+.36*np.clip(movement-.70*last[1],-.55,.55)
        if features is None and n>=3 and obs[9:12].all():
            unit=ref/max(np.linalg.norm(ref),1.e-7)
            forward=np.dot(unit,drift)
            walls=obs[13:21].reshape(2,4)
            features=np.r_[state[3],np.linalg.norm(obs[3:6]),forward,np.linalg.norm(drift),
                           np.linalg.norm(drift-forward*unit),walls.min(1),walls.mean(1),
                           obs[3:6]@unit,obs[:3]@unit/max(np.linalg.norm(obs[:3]),.01),np.linalg.norm(ref)]
            if isinstance(arm,int):
                option=arm
            else:
                x,scale,returns,margin=model
                ds=np.minimum(((x-features)/scale)**2,6.).mean(1)
                ids=np.argsort(ds)[:32]
                value=np.average(returns[ids],axis=0,weights=1/(.20+ds[ids]))
                if value.max()>margin:
                    option=1+int(value.argmax())
        stride,comp=OPTIONS[option]
        if option:
            ref=cam.limited(stride*ref-comp*drift,max(.78,np.linalg.norm(base)))
        last=(pos.copy(),ref.copy())
        return np.broadcast_to(ref,moves.shape)

    r,_,_=exp.nav.episode(row,flow,team,'rule',12,None,exp.nav.SEED+index,first_contact_ends=True,
                          image_guidance='forks',active_speed_mm_s=1.5,candidate_transform=transform)
    return dict(index=index,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
                target=row['targets'][i],flow=flow,ending=r['ending'],time_s=r['time_s'],actual_s=r['elapsed_s'],
                decisions=n,feature=features.tolist() if features is not None else None,option=option)


def fixed(pool,indices,split,stage):
    result=[]
    for arm in range(len(OPTIONS)):
        path=OUT/f'{stage}_{arm}.json'
        if not path.exists():
            runs=list(pool.map(simulate,[(idx,split,arm,None) for idx in indices],chunksize=2))
            exp.save(path,runs)
        result.append(exp.load(path))
    return result


def value_table(data):
    base=data[0]
    x=[];returns=[]
    for i,r in enumerate(base):
        if r['feature'] is None:
            continue
        assert all(np.allclose(r['feature'],other[i]['feature']) for other in data)
        x.append(r['feature'])
        # Penalise a lost historical success 1.5x as much as a rescued failure is rewarded.
        delt=np.array([int(z[i]['ending']=='success')-int(r['ending']=='success') for z in data[1:]])
        returns.append(np.where(delt<0,delt*1.5,delt))
    x=np.array(x)
    return x,x.std(0).clip(.04),np.array(returns)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(method='One decision after the third valid-or-later measured control sample; paired full-episode Monte Carlo returns of 4 options. Keep previous CNN and bounded action interface.',
                  margin_candidates=[0.,.045,.10,.18],options=OPTIONS,training_indices=[TRAIN_START,TRAIN_START+TRAIN_COUNT],
                  source_sha256=cam.digest(__file__),parent=cam.digest(hist.PARENT))
    cam.fix_json(OUT/'protocol.json',protocol)
    panel=exp.load(hist.OUT/'cohorts.json')['validation']
    with ProcessPoolExecutor(max_workers=8,initializer=cam.single_thread) as pool:
        train=fixed(pool,list(range(TRAIN_START,TRAIN_START+TRAIN_COUNT)),'train','train')
        x,scale,returns=value_table(train)
        np.savez_compressed(OUT/'option_values.npz',x=x,scale=scale,returns=returns)
        vals=fixed(pool,[r['index'] for r in panel],'test','validation')
        baseline=exp.load(hist.OUT/'validation/parent.json')
        for a,b in zip(baseline,vals[0],strict=True):
            assert a['ending']==b['ending'] and a['time_s']==b['time_s'] and a['decisions']==b['decisions']
        candidates={}
        for margin in protocol['margin_candidates']:
            out=[]
            for i,r in enumerate(vals[0]):
                option=0
                if r['feature'] is not None:
                    ds=np.minimum(((x-r['feature'])/scale)**2,6.).mean(1)
                    ids=ds.argsort()[:32]
                    value=np.average(returns[ids],axis=0,weights=1/(.20+ds[ids]))
                    if value.max()>margin:
                        option=int(value.argmax())+1
                out.append(vals[option][i])
            candidates[margin]=exp.metrics(vals[0],out)
        margin=max(candidates,key=lambda k:(exp.ranking(candidates[k]),k))
        best=candidates[margin]
        fixed_scores=[exp.metrics(vals[0],v) for v in vals]
        cam.fix_json(OUT/'selection.json',dict(margin=margin,validation={str(k):v for k,v in candidates.items()},
                     fixed=fixed_scores,decision='confirm' if best['score']>0 and best['safe']>fixed_scores[0]['safe'] else 'stop at validation'))
        print('MC validation',best,'baseline',fixed_scores[0],flush=True)
        if best['score']>0 and best['safe']>fixed_scores[0]['safe']:
            # This supplementary preselected branch shares the registration of the first independent panel.
            cases=exp.load(hist.OUT/'cohorts.json')['test']
            frozen=(x,scale,returns,margin)
            path=OUT/'test.json'
            if not path.exists():
                exp.save(path,list(pool.map(simulate,[(r['index'],'test','learned',frozen) for r in cases],chunksize=2)))
            exp.save(OUT/'test_summary.json',study.paired(exp.load(hist.OUT/'test/parent.json'),exp.load(path)))


if __name__=='__main__':
    main()
