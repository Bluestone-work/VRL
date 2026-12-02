"""Audit action switches and same-history masked-input decisions on frozen, simultaneous pair replays."""
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.evaluate_simultaneous_release import frozen
from scripts.v3.full_navigation_panel import OUT
from scripts.v3.full_navigation_episode import episode
from marl.v3.local_camera import FEATURE_COUNT, RAY_LENGTH, SLOTS

DEST = OUT/'camera_action_audit'


def probe(net, method, histories):
    x=torch.as_tensor(np.stack(histories))
    valid=torch.ones((len(x),12),dtype=torch.bool)
    def choose(values):
        scores=net(values,valid)
        return (scores[0] if method=='ppo' else scores).argmax(1).numpy()
    with torch.inference_mode():
        original=choose(x)
        choices={}
        for feature,sl,value in [('particles',slice(21,FEATURE_COUNT),0.),('wall',slice(13,21),RAY_LENGTH),
                                 ('peer',slice(FEATURE_COUNT,None),0.)]:
            altered=x.clone()
            altered[:,:,sl]=value
            choices[feature]=choose(altered)
    return original,choices


def decisions(net,method,items):
    orig,masked=probe(net,method,[v[2] for v in items])
    prev={}
    rows=[]
    for (t,i,h,a,key),pred,idx in zip(items,orig,range(len(items))):
        assert pred==a
        slots=h[:,21:FEATURE_COUNT].reshape(len(h),SLOTS,7)[:,:,0].astype(bool)
        old=prev.get(i)
        rows.append(dict(time_s=round(t,6),cluster=i+1,key_index=key,action=int(a),
                         comparable=old is not None,switch=old is not None and old[0]!=a,
                         new_key=old is not None and old[1]!=key,
                         n_particles=int(slots[-1].sum()),history_particles=bool(slots.any()),
                         **{'without_'+k:int(v[idx]) for k,v in masked.items()}))
        prev[i]=a,key
    return rows


def audit(job):
    row,rec=job
    m=rec['method']
    net=frozen(m,rec['seed'],rec['round'])
    items=[]
    result,_,trace=episode(row,rec['flow'],'pair',m,12,net,rec['seed'],trace=True,
                            on_decision=lambda *args:items.append(args))
    assert all(rec[k]==v for k,v in result.items())
    if rec.get('trace'):
        with np.load(OUT/'traces'/rec['trace']) as old:
            assert np.array_equal(trace,old['trace'])
    ds=decisions(net,m,items)
    if rec.get('trace'):
        with (DEST/(m+'_decisions.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=ds[0])
            writer.writeheader();writer.writerows(ds)
    commands=trace[:,9:12]
    lengths=np.linalg.norm(commands,axis=1)
    comparable=(lengths[:-1]>.1)&(lengths[1:]>.1)
    large=(np.sum(commands[:-1]*commands[1:],axis=1)<.5*lengths[:-1]*lengths[1:]) & comparable
    counts=dict(decisions=len(ds),comparable=sum(r['comparable'] for r in ds),switches=sum(r['switch'] for r in ds),
                detected=sum(r['n_particles']>0 for r in ds),history_detected=sum(r['history_particles'] for r in ds),
                switch_no_history=sum(r['switch'] and not r['history_particles'] for r in ds),
                switch_new_key=sum(r['switch'] and r['new_key'] for r in ds),
                switches_changed_by_mask=sum(r['switch'] and r['without_particles']!=r['action'] for r in ds),
                command_comparable=int(comparable.sum()),command_turn60=int(large.sum()),
                **{f'change_{k}':sum(r['action']!=r['without_'+k] for r in ds) for k in ('particles','wall','peer')})
    return dict(task=row['id'],flow=rec['flow'],method=m,seed=rec['seed'],illustrated=bool(rec.get('trace')),**counts)


def inputs():
    panel={r['id']:r for r in json.loads((OUT/'panel.json').read_text())['test']}
    return [(panel[r['task']],r) for r in map(json.loads,(OUT/'frozen_pairs.jsonl').read_text().splitlines())
            if r['method'] in ('ppo','dqn')]


if __name__=='__main__':
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    jobs=sorted(inputs(),key=lambda j:not j[1].get('trace'))
    with Pool(16) as pool,(DEST/'per_replay.csv').open('w') as f:
        writer=None
        for r in pool.imap_unordered(audit,jobs):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=r)
                writer.writeheader()
            writer.writerow(r);f.flush()
