"""Compare camera-based adaptive tracking with the same 12-way discrete decision interface."""
from pathlib import Path
import json
from multiprocessing import get_context
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_corridor_navigation as corridor
from scripts.v3 import visual_escape_navigation as exp

SERVO_OUT=exp.OUT.parent/'visual_servo'
SETTINGS={'fast':(9.,0.,0.),'damped':(8.,.48,.20),'adaptive':(9.,.85,.45),'tight':(12.,1.5,.55)}


class VisualServo:
    def __init__(self,name):
        self.gain,self.cross_weight,self.feedforward=SETTINGS[name]
        self.goal=self.anchor=None
        self.bias=np.zeros(3)
        self.stamp=None

    def __call__(self,pos,vel,seen,cmd,goal,ref,offset,now,stamp,speed):
        from marl.v3.waypoint_dqn import bounded
        if self.goal is None:
            self.anchor=pos.copy()
        elif np.linalg.norm(self.goal-goal)>.01:
            self.anchor=self.goal.copy()
        self.goal=goal.copy()
        axis=goal-self.anchor
        axis/=max(np.linalg.norm(axis),1e-7)
        transverse=lambda x:x-np.dot(x,axis)*axis
        if self.stamp!=stamp and seen.all():
            residual=bounded(vel/speed-cmd)
            self.bias=.93*self.bias+.07*residual
        self.stamp=stamp
        along=np.dot(offset,axis)
        # For an advance, reject persistent sideways tracking error. A chosen lateral
        # offset moves the desired line as well. Hold and retreat keep their own references.
        adjust=np.zeros(3)
        if along>.1:
            err=transverse(self.anchor+offset-pos)
            adjust=self.cross_weight*bounded(err/.45)-self.feedforward*transverse(self.bias)
        return self.gain*(ref-pos-.06*vel)/(max(1.,self.gain*np.linalg.norm(ref-pos-.06*vel)))+adjust


def job(args):
    j,servo,arm,name,ck=args
    row,team,f=exp.nav.random_route(j,'test')
    net=exp.cached(name,ck) if arm in ('dqn','prior') else None
    r,_,_=exp.nav.episode(row,f,team,'dqn' if net else 'rule',12,net,exp.nav.SEED+j,
            first_contact_ends=True, visual_servo=VisualServo(servo) if servo else None,
            visual_features=corridor.CorridorFeatures() if net is not None else None)
    i=int(team[-1])
    return dict(index=j,anatomy=row['task']['anatomy'],scene_seed=row['task']['seed'],flow=f,
                start=row['starts'][i],target=row['targets'][i],ending=r['ending'],safe=r['safe'],
                time_s=r['time_s'],arrival_s=r['arrival_s'][i],actions=r['action_counts'][i])


def evaluate(pool,panel,group,servo,arm='rule',name='',ck=''):
    path=SERVO_OUT/f'{group}_{servo or "stock"}_{arm}.jsonl'
    if not path.exists():
        rows=pool.map(job,[(r['index'],servo,arm,name,ck) for r in panel],chunksize=2)
        assert all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,panel))
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows=list(map(json.loads,path.read_text().splitlines()))
    rank=(sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),-np.mean([r['time_s'] for r in rows]))
    print(group,servo,arm,rank,flush=True)
    return rank


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=['select','confirm'],required=True)
    ap.add_argument('--workers',type=int,default=10)
    args=ap.parse_args()
    torch.set_num_threads(1)
    SERVO_OUT.mkdir(exist_ok=True)
    path=SERVO_OUT/'panels.json'
    ref=json.loads((corridor.OUT/'panels.json').read_text())
    with get_context('fork').Pool(args.workers) as pool:
        if not path.exists():
            old=sum((list(x) for x in exp.get_panels()),[])+json.loads((exp.nav.OUT/'flow_observations/new_routes.json').read_text())
            old+=ref['dev']+ref['confirm']+json.loads((corridor.SRC/'panels.json').read_text())['confirm']
            key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
            used={key(r) for r in old}
            seeds={int(r['scene_seed']) for r in old}
            new=[]
            j=110000
            while len(new)<768:
                for r in pool.map(exp.route_info,range(j,j+160),chunksize=4):
                    if key(r) not in used and r['scene_seed'] not in seeds and len(new)<768:
                        new.append(r);used.add(key(r));seeds.add(r['scene_seed'])
                j+=160
            path.write_text(json.dumps(dict(dev=ref['dev'],confirm=new)))
        panel=json.loads(path.read_text())
        if args.phase=='select':
            ranks={n:evaluate(pool,panel['dev'],'dev',n) for n in SETTINGS}
            (SERVO_OUT/'tracker.json').write_text(json.dumps(dict(selected=max(SETTINGS,key=ranks.get),dev=ranks)))
        else:
            selection=json.loads((corridor.OUT/'selection.json').read_text())
            ck,name=selection['trained'],selection['name']
            servo=json.loads((SERVO_OUT/'tracker.json').read_text())['selected']
            (SERVO_OUT/'selection.json').write_text(json.dumps(dict(servo=servo,name=name,trained=ck,
                primary='paired safe arrivals, adaptive tracker DQN vs stock rule',
                controls=['rule on identical tracker','DQN on stock tracker'])))
            for tracker,arm in [('', 'rule'),(servo,'dqn'),(servo,'rule'),('','dqn'),(servo,'prior')]:
                evaluate(pool,panel['confirm'],'confirm',tracker,arm,name,'' if arm=='prior' else ck)

if __name__=='__main__':
    main()
