"""Generate 12 matched rollout targets at each training decision."""
import argparse
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.single_encounters import DEST, TEAMS, HORIZON, read, write, run, scenario


@lru_cache(maxsize=1)
def rows():
    groups=json.loads((DEST/'panel.json').read_text())
    return {r['id']:r for group in groups.values() for r in group}


def scene(anchor):
    return scenario(rows()[anchor['task']],anchor['team'],anchor['variant'])


def extras(anchor):
    row=scene(anchor)
    _,states,series,_=run(row,anchor['team'],anchor['flow'])
    def state(j):
        step,digest,action=states[j]
        geo=series[step-1,0] if step else row['length_mm'][TEAMS.index(anchor['team'])]
        return dict(anchor,index=j,step=step,digest=digest,baseline_action=action,start_geo=geo)
    j=max(i for i,s in enumerate(states) if s[0]<=max(0,anchor['event_step']-2))
    return state(j) if j!=anchor['index'] else None


def window(data,anchor,res):
    data=data[anchor['step']:]
    geo,wall,events,gap,along,part=data.T
    progress=anchor['start_geo']-geo[-1]
    backward=np.diff(np.r_[anchor['start_geo'],geo]).clip(min=0.)
    contact=bool(wall.sum()>0 or events.sum()>0 or part.sum()>0)
    total=(progress - 4.*contact - 2.*wall.sum() - 2.*events.sum() -
           .05*np.maximum(0.,1.-gap/.20).clip(0.,1.).sum() -
           (backward*np.minimum(1.,np.maximum(0.,-along))).sum() -
           5.*res['lost'] + .3*res['success'])
    return dict(score=float(total),contact=contact,progress=float(progress),wall=float(wall.sum()),
                particle_events=int(events.sum()),min_gap=float(gap.min()))


def branch(job):
    j,anchor,act=job
    r,_,series,h=run(scene(anchor),anchor['team'],anchor['flow'],anchor=anchor,force=act,stop=anchor['step']+HORIZON)
    return j,act,window(series,anchor,r),h if act==anchor['baseline_action'] else None


def main(workers):
    train=read(DEST/'train_anchors.jsonl')
    rng=np.random.default_rng(82)
    clean=[r for r in train if r['kind']=='clean']
    keep=[r for r in train if r['kind']!='clean']+[clean[k] for k in sorted(rng.choice(len(clean),min(60,len(clean)),replace=False))]
    with get_context('fork').Pool(workers) as pool:
        # A later pre-event decision reduces the delay between action and feedback for rare events.
        more=pool.map(extras,[r for r in keep if r['kind'] in ('wall','particle_contact','backslip')])
        keep.extend(r for r in more if r is not None)
        write(DEST/'train_windows.jsonl',keep)
        jobs=[(j,r,a) for j,r in enumerate(keep) for a in range(12)]
        histories=[None]*len(keep)
        scores=np.full((len(keep),12),np.nan)
        with (DEST/'counterfactual_returns.jsonl').open('w') as f:
            for j,a,stats,h in pool.imap_unordered(branch,jobs,chunksize=2):
                scores[j,a]=stats['score']
                if h is not None:
                    histories[j]=h
                f.write(json.dumps(dict(window=j,action=a,**stats))+'\n')
        assert np.isfinite(scores).all() and all(h is not None for h in histories)
        np.savez_compressed(DEST/'train_returns.npz',histories=np.stack(histories),scores=scores)
        print(len(keep),'windows',len(jobs),'verified branches',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=18)
    args=parser.parse_args()
    torch.set_num_threads(1)
    main(args.workers)
