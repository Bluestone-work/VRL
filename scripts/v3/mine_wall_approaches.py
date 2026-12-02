"""Collect baseline approaches including visually close, genuinely safe wall passages."""
import argparse
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.build_wall_cases import DEST,case_scene,read,run,write
from scripts.v3.train_wall_policy import mask_features


def mine(anchor):
    steps=[]; frames=[]; images=[]; choices=[]
    def view(tile,pos):
        images.append(tile.local_masks(pos))
    def decision(step,h,a):
        steps.append(step);frames.append(h.copy());choices.append(a)
    result,_,series,_=run(case_scene(anchor),anchor['team'],anchor['flow'],wall_view=view,on_history=decision)
    assert result['safe']==anchor['safe'] and len(steps)==len(images)
    # Exclude decisions made after the first contact. These are prevention labels.
    touch=np.flatnonzero((series[:,1]>0)|(series[:,2]>0)|(series[:,5]>0))
    cutoff=touch[0] if len(touch) else len(series)
    steps=np.asarray(steps)
    valid=np.flatnonzero(steps<=cutoff)
    positive=np.array([series[t:t+20,1].sum()>0 for t in steps])
    neg=valid[~positive[valid]]
    # Same visual cue the controller already has, independent of true physical clearance.
    proximity=[np.min(frames[j][-1,13:21]) for j in neg]
    close=neg[np.argsort(proximity,kind='stable')[:2]]
    spread=neg[np.linspace(0,len(neg)-1,min(4,len(neg))).astype(int)] if len(neg) else []
    keep=sorted(set(spread)|set(close)|set(valid[positive[valid]]))
    out=[]
    for j in keep:
        out.append((dict(task=anchor['task'],team=anchor['team'],flow=anchor['flow'],source=anchor['source'],
                        variant=anchor['variant'],step=int(steps[j]),action=choices[j],wall_next_2s=bool(positive[j])),
                    frames[j],mask_features(images[j],frames[j])))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    torch.set_num_threads(1)
    anchors=[a for a in read(DEST/'train_anchors.jsonl') if a['variant']=='natural' or a['kind']=='wall']
    with get_context('fork').Pool(args.workers) as pool:
        items=[obs for seq in pool.imap(mine,anchors) for obs in seq]
    write(DEST/'approaches.jsonl',[r for r,_,_ in items])
    np.savez_compressed(DEST/'approaches.npz',history=np.stack([h for _,h,_ in items]),
                        mask_descriptors=np.stack([x for _,_,x in items]))
    print('approaches',len(items),sum(r['wall_next_2s'] for r,_,_ in items),flush=True)
