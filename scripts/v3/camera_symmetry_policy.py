"""Optical inference averaged across consistent axis reflections and stereo-axis permutations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_camera_history as study

hist, cam, exp, OUT = study.hist, study.cam, study.exp, study.OUT


class SymmetricPolicy(nn.Module):
    def __init__(self, actor, history):
        super().__init__()
        self.actor=actor
        elements=list(product((1,-1),(1,-1),(1,-1),(False,True)))
        n=len(elements)
        width=cam.WIDTH + (12 if history else 0)
        channel_count=6 if history else 2
        state_order=torch.arange(width).repeat(n,1)
        sign_state=torch.ones(n,width)
        src=torch.arange(channel_count*27*27).reshape(-1,2,27,27)
        imap=[]
        inverse=[]
        inverse_sign=[]
        triplets=[0,4,7,10,14,17]
        for slot in range(5):
            triplets.extend([21+7*slot,24+7*slot])
        if history:
            triplets.extend([55,58,61,64])
        for i,(sx,sy,sz,swap) in enumerate(elements):
            order=[0,2,1] if swap else [0,1,2]
            s=torch.tensor([sx,sy,sz])
            for k in triplets:
                state_order[i,k:k+3]=torch.tensor(order)+k
                if k!=10:
                    sign_state[i,k:k+3]=s[order]
            images=src.flip([-1]) if sx < 0 else src
            views=[images[:,vi].flip([-2]) if sign < 0 else images[:,vi] for vi,sign in enumerate((sy,sz))]
            imap.append(torch.stack(views[::-1] if swap else views,1).flatten())
            inverse.append(order)
            inverse_sign.append([sx,sy,sz])
        self.register_buffer('image_idx',torch.stack(imap))
        self.register_buffer('state_idx',state_order)
        self.register_buffer('state_sign',sign_state)
        self.register_buffer('inverse_idx',torch.tensor(inverse))
        self.register_buffer('inverse_sign',torch.tensor(inverse_sign))

    def forward(self,image,state):
        if len(image)!=1:
            raise ValueError('Deployment uses one decision at a time')
        views=image.flatten()[self.image_idx].reshape(-1,*image.shape[1:])
        states=state.flatten()[self.state_idx]*self.state_sign
        mean,value=self.actor(views,states)
        residual=(mean.gather(1,self.inverse_idx)*self.inverse_sign).mean(0,keepdim=True)
        return residual,value.mean().reshape(1)


normal_load=hist.load_model


@lru_cache(maxsize=3)
def load_symmetric(path,history):
    return SymmetricPolicy(normal_load(path,history),history).eval()


def replay(job):
    # Each rollout worker runs a single episode at a time. Reuse the locked camera and servo entry point.
    with patch.object(hist,'load_model',load_symmetric):
        return hist.rollout(job)[0]


def evaluate(pool, cohort, split, arm):
    directory=OUT/split
    directory.mkdir(exist_ok=True)
    path=directory/f'sym_{arm}.json'
    if not path.exists():
        filename=hist.PARENT if arm=='parent' else OUT/(arm+'.pt')
        jobs=[(r['index'],'test',str(filename),arm.startswith('history'),False) for r in cohort]
        exp.save(path,list(pool.map(replay,jobs,chunksize=2)))
    rows=exp.load(path)
    if any(any(r[k]!=p[k] for k in exp.ID) for r,p in zip(rows,cohort,strict=True)):
        raise ValueError('Unmatched test panel')
    return rows


def run(phase,workers):
    panel=exp.load(OUT/'cohorts.json')
    design=dict(intervention='Average CNN residual predictions over all 16 consistent orthogonal camera-axis transformations, mapped back to original coordinates.',
                candidates='Frozen parent and validation-selected three-frame model; choose on validation only.',
                comparisons='Secondary family: symmetry-selected model vs parent, and three-frame model vs parent. Report Holm-adjusted p values in addition to the original raw primary comparison.',
                control='Run the same parent weights with and without symmetry averaging.',
                code=cam.digest(__file__),panel=cam.digest(OUT/'cohorts.json'))
    cam.fix_json(OUT/'symmetry_protocol.json',design)
    with ProcessPoolExecutor(max_workers=workers,initializer=cam.single_thread) as pool:
        base_val=evaluate(pool,panel['validation'],'validation','parent')
        base_test=evaluate(pool,panel['test'],'test','parent')
        if phase=='parent':
            return
        hist_lock=exp.load(OUT/'selection.json')
        h=hist_lock['selected']
        hist_val=evaluate(pool,panel['validation'],'validation',h)
        ref=exp.load(OUT/'validation/parent.json')
        scores={k:exp.metrics(ref,x) for k,x in [('parent',base_val),(h,hist_val)]}
        selected=max(scores,key=lambda k:exp.ranking(scores[k]))
        cam.fix_json(OUT/'symmetry_selection.json',dict(selected=selected,validation=scores,
                     weights_sha256=cam.digest(hist.PARENT if selected=='parent' else OUT/(selected+'.pt'))))
        applied=base_test if selected=='parent' else evaluate(pool,panel['test'],'test',h)
        ref=exp.load(OUT/'test/parent.json')
        hist_test=exp.load(OUT/f'test/{h}.json')
    stats=dict(symmetry_selected=study.paired(ref,applied),same_weights_parent=study.paired(ref,base_test),
               selected_vs_sym_parent=study.paired(base_test,applied),three_frames=study.paired(ref,hist_test),
               symmetry_vs_same_source=study.paired(ref if selected=='parent' else hist_test,applied))
    order=sorted(['symmetry_selected','three_frames'],key=lambda k:stats[k]['mcnemar_p'])
    first,second=order
    stats[first]['holm_p']=min(1.,2*stats[first]['mcnemar_p'])
    stats[second]['holm_p']=max(stats[first]['holm_p'],stats[second]['mcnemar_p'])
    exp.save(OUT/'symmetry_results.json',stats)
    print(selected,stats['symmetry_selected'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=('parent','final'),default='final')
    ap.add_argument('--workers',type=int,default=16)
    a=ap.parse_args()
    run(a.phase,a.workers)
