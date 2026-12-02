"""Greedy policy on the mean Q of several trained rule-prior DQN checkpoints (same observation)."""
import argparse
from collections import Counter
from functools import lru_cache, partial
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp

B=exp.OUT/'biplane_guidance_1p50'


class Ensemble(nn.Module):
    def __init__(self,members):
        super().__init__()
        self.members=nn.ModuleList(members)
    def forward(self,history,mask):
        return torch.stack([m(history,mask) for m in self.members]).mean(0)


@lru_cache(maxsize=2)
def load(spec):
    members=[]
    for item in spec.split(','):
        arm,path=item.split('=',1)
        net=exp.centered.CameraQ(arm)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        members.append(net.eval())
    widths={m.scalar for m in members}
    assert len(widths)==1
    return Ensemble(members).eval()


exp.load_net=lambda arm,path: load(path)
run=partial(exp.rollout,active_speed_mm_s=1.5,image_guidance='pursuit')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label')
    ap.add_argument('members',nargs='+',help='arm=weights.pt')
    ap.add_argument('--panel',choices=('validation','confirm'),default='validation')
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args()
    torch.set_num_threads(1)
    spec=','.join(a.members)
    arm=a.members[0].split('=')[0]
    panel=json.loads((exp.OUT/'panels.json').read_text())[a.panel]
    with get_context('fork').Pool(a.workers) as pool:
        rows=[r for r,_ in pool.imap(run,[(arm,p['index'],'test',spec,0.,0) for p in panel],chunksize=2)]
    out=B/'q_ensemble'; out.mkdir(exist_ok=True)
    exp.save_json(out/f'{a.panel}_{a.label}.json',rows)
    print(a.label,a.panel,dict(Counter(r['ending'] for r in rows)),flush=True)
