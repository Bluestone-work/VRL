"""Use only the last registered waypoint and the active waypoint to estimate cross-track error."""
from pathlib import Path
import argparse
import json
from multiprocessing import get_context
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_escape_navigation as exp

class CorridorFeatures(exp.LocalFeatures):
    def __init__(self):
        super().__init__()
        self.anchor=None

    def __call__(self,obs,moves,masks,pos,now):
        goal=pos+obs[:3]
        if self.goal is None:
            self.anchor=pos.copy()
        elif np.linalg.norm(self.goal-goal)>.01:
            self.anchor=self.goal.copy()
        raw=super().__call__(obs,moves,masks,pos,now).reshape(12,-1)
        line=goal-self.anchor
        line/=max(np.linalg.norm(line),1e-6)
        off=pos-self.anchor
        cross=off-line*np.dot(off,line)
        vel=obs[3:6]
        cross_v=vel-line*np.dot(vel,line)
        desired=-cross-.35*cross_v
        steer=moves-moves[0]
        along=steer@line
        steer=steer-np.outer(along,line)
        # Difference in squared lateral error predicted after one offset move.
        reduction=2*(steer@desired)-(steer*steer).sum(1)
        raw[:,3]=np.clip(reduction,-1.5,1.5)
        return raw.ravel()


SRC=exp.OUT
OUT=exp.CORRIDOR_OUT


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=14)
    ap.add_argument('--episodes',type=int,default=1024)
    args=ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    original=json.loads((SRC/'panels.json').read_text())
    with get_context('fork').Pool(args.workers) as pool:
        manifest=OUT/'panels.json'
        if not manifest.exists():
            old=sum((list(x) for x in exp.get_panels()),[])+json.loads((exp.nav.OUT/'flow_observations/new_routes.json').read_text())
            all_used=old+original['dev']+original['confirm']
            key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
            used={key(r) for r in all_used}
            seeds={int(r['scene_seed']) for r in all_used}
            new=[]
            j=90000
            while len(new)<640:
                for r in pool.map(exp.route_info,range(j,j+160),chunksize=4):
                    if key(r) not in used and r['scene_seed'] not in seeds and len(new)<640:
                        new.append(r);used.add(key(r));seeds.add(r['scene_seed'])
                j+=160
            manifest.write_text(json.dumps(dict(dev=original['dev'],confirm=new)))
        panels=json.loads(manifest.read_text())
        dev=panels['dev']
        names=['track','track_soft','track_escape','track_firm']
        ranks={n:exp.evaluate(pool,dev,'dev',n,root=OUT) for n in names}
        name=max(names,key=ranks.get)
        exp.train(pool,name,args.episodes,root=OUT)
        keys=[f'{name}_train{n}.pt' for n in [args.episodes//4,args.episodes//2,args.episodes]]
        ranks={k:exp.evaluate(pool,dev,'dev',name,k,root=OUT) for k in keys}
        best=max(keys,key=ranks.get)
        (OUT/'selection.json').write_text(json.dumps(dict(name=name,trained=best,dev=ranks,
             primary='trained vs rule, safe arrival',secondary='untrained prior vs rule'),indent=2))
        for arm,ck in [('rule',''),(name,best),(name,'')]:
            exp.evaluate(pool,panels['confirm'],'confirm',arm,ck,root=OUT)

if __name__=='__main__':
    main()
