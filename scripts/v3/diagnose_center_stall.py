"""Re-run selected centre-camera DQNs on the 768 test routes with the hold action restricted at decision time."""
import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp
from marl.v3 import center_camera_dqn as centered

ROOT=exp.OUT/'biplane_guidance_1p50'
OUT=ROOT/'stall_diagnosis'
HOLD=11


class Restricted(torch.nn.Module):
    """'nohold' never holds; 'breaker' allows at most `limit` consecutive holds."""
    def __init__(self,net,mode,limit=2):
        super().__init__()
        self.net,self.mode,self.limit,self.run=net,mode,limit,0

    def forward(self,h,mask):
        q=self.net(h,mask).clone()
        if self.mode=='nohold' or self.run>=self.limit:
            q[:,HOLD]=-torch.inf
        self.run=self.run+1 if int(q.argmax(1)[0])==HOLD else 0
        return q


def rollout(job):
    arm,ck,mode,j=job
    net=exp.load_net(arm,str(ROOT/f'forks_dqn_{arm}'/f'{arm}_forks_{ck}.pt'))
    policy=net if mode=='original' else Restricted(net,mode)
    row,team,flow=exp.nav.random_route(j,'test');i=int(team[-1])
    r,_,_=exp.nav.episode(row,flow,team,'dqn',12,policy,exp.nav.SEED+j,first_contact_ends=True,
        active_speed_mm_s=1.5,image_guidance='forks',center_camera=centered.CameraInputs(arm))
    return dict(arm=arm,mode=mode,index=j,flow=flow,ending=r['ending'],time_s=r['time_s'],
                final_route_mm=r['final_route_mm'],min_gap_mm=r['min_gap_mm'],action_counts=r['action_counts'][i])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--arms',nargs='+',default=['center_base','center_cnn','center_flow'])
    parser.add_argument('--modes',nargs='+',default=['nohold','breaker'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    test=json.loads((exp.OUT/'panels.json').read_text())['confirm']
    summary=[]
    with get_context('fork').Pool(args.workers) as pool:
        for arm in args.arms:
            ck=json.loads((ROOT/f'forks_dqn_{arm}'/'selection.json').read_text())['episodes']
            original=json.loads((ROOT/f'forks_dqn_{arm}'/'confirm.json').read_text())
            for mode in args.modes:
                path=OUT/f'{arm}_{mode}.json'
                if not path.exists():
                    rows=pool.map(rollout,[(arm,ck,mode,r['index']) for r in test],chunksize=1)
                    exp.save_json(path,rows)
                rows=json.loads(path.read_text())
                c=Counter(r['ending'] for r in rows)
                summary.append(dict(arm=arm,checkpoint=ck,mode=mode,success=c['success'],collision=c['collision'],
                    timeout=c['timeout'],lost=c['lost'],
                    gains=sum(a['ending']!='success' and b['ending']=='success' for a,b in zip(original,rows)),
                    losses=sum(a['ending']=='success' and b['ending']!='success' for a,b in zip(original,rows)),
                    timeout_to_success=sum(a['ending']=='timeout' and b['ending']=='success' for a,b in zip(original,rows)),
                    timeout_to_collision=sum(a['ending']=='timeout' and b['ending']=='collision' for a,b in zip(original,rows))))
                print(summary[-1],flush=True)
    exp.table(OUT/'summary.csv',summary)


if __name__=='__main__':
    main()
