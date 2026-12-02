"""Triangulate visible silhouette midlines in the two camera crops and track them locally."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_servo_comparison as servo
from scripts.v3 import visual_escape_navigation as exp

OUT=exp.OUT.parent/'visual_lumen'
OFFSETS=np.arange(-37,38)*.04


def cross_section(masks,axis,look):
    """Intersect normal scanlines with the connected foreground containing the lookahead."""
    rows=[]
    shifts=[]
    for mask,axes in zip(masks,((0,1),(0,2))):
        along=axis[list(axes)]
        length=np.linalg.norm(along)
        if length<.18:
            continue
        normal=np.array([-along[1],along[0]])/length
        coordinates=40+(look*along+OFFSETS[:,None]*normal)/.04
        px=np.rint(coordinates).astype(int)
        inside=((px>=0)&(px<=80)).all(1)
        px=px.clip(0,80)
        inside &= mask[px[:,1],px[:,0]].astype(bool)
        hits=np.flatnonzero(~inside)
        left=hits[hits<37]
        right=hits[hits>37]
        if not inside[37] or not len(left) or not len(right):
            continue
        edge1,edge2=OFFSETS[[left[-1],right[0]]]
        row=np.zeros(3)
        row[list(axes)]=normal
        rows.append(row)
        shifts.append((edge1+edge2)/2)
    if not rows:
        return np.zeros(3),0
    a=np.array(rows)
    # Weak ridge term for near-parallel silhouette normals.
    correction=a.T@np.linalg.solve(a@a.T+.09*np.eye(len(a)),shifts)
    return correction,len(rows)


class LumenTracking:
    def __init__(self,strength):
        self.strength=strength
        self.previous_goal=None
        self.anchor=None
        self.offset=np.zeros(3)
        self.age=0
        self.seen=0
        self.adaptive=servo.VisualServo('damped')

    def observe(self,obs,moves,masks,pos,now):
        goal=pos+obs[:3]
        if self.previous_goal is None:
            self.anchor=pos.copy()
        elif np.linalg.norm(self.previous_goal-goal)>.01:
            self.anchor=self.previous_goal.copy()
        self.previous_goal=goal
        axis=goal-self.anchor
        axis/=max(np.linalg.norm(axis),1e-7)
        self.offset,self.seen=cross_section(masks,axis,min(.45,np.linalg.norm(obs[:3])))
        self.age=now
        self.origin=pos.copy()
        self.axis=axis
        return obs

    def control(self,pos,vel,seen,cmd,goal,ref,offset,now,stamp,speed):
        u=self.adaptive(pos,vel,seen,cmd,goal,ref,offset,now,stamp,speed)
        if np.dot(offset,self.axis)>.1 and self.seen:
            advanced=pos-self.origin
            err=self.offset-(advanced-self.axis*np.dot(advanced,self.axis))
            d=np.linalg.norm(goal-pos)
            gain=self.strength*np.clip((d-.18)/.6,0,1)
            u+=gain*(err-.10*(vel-np.dot(vel,self.axis)*self.axis))
        return u


def episode(args):
    j,strength,arm,name,ck=args
    row,team,f=exp.nav.random_route(j,'test')
    tracker=LumenTracking(strength)
    features=servo.corridor.CorridorFeatures() if arm in ('dqn','prior') else None
    def observe(*inputs):
        h=tracker.observe(*inputs)
        return features(*inputs) if features is not None else h
    net=exp.cached(name,ck) if features is not None else None
    r,_,_=exp.nav.episode(row,f,team,'dqn' if net else 'rule',12,net,exp.nav.SEED+j,first_contact_ends=True,
                          visual_features=observe,visual_servo=tracker.control)
    i=int(team[-1])
    return dict(index=j,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],
                start=row['starts'][i],target=row['targets'][i],flow=f,ending=r['ending'],safe=r['safe'],
                time_s=r['time_s'],arrival_s=r['arrival_s'][i],actions=r['action_counts'][i])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--phase',choices=['dev','confirm','ablate'],required=True)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    panels=json.loads((servo.SERVO_OUT/'panels.json').read_text())
    if args.phase=='dev':
        arms=[(k,'rule','','') for k in [.7,1.8,3.5]]
    else:
        selected=json.loads((servo.corridor.OUT/'selection.json').read_text())
        k=json.loads((OUT/'dev_selection.json').read_text())['strength']
        arms=[(k,'dqn',selected['name'],selected['trained']),(k,'rule','',''),(k,'prior',selected['name'],'')]
        if args.phase=='ablate':
            arms=[(0.,'dqn',selected['name'],selected['trained']),(0.,'rule','','')]
    with get_context('fork').Pool(args.workers) as pool:
        ranks={}
        for k,arm,name,ck in arms:
            path=OUT/f'{args.phase}_{k}_{arm}.jsonl'
            if not path.exists():
                panel=panels['dev' if args.phase=='dev' else 'confirm']
                records=pool.map(episode,[(r['index'],k,arm,name,ck) for r in panel],chunksize=2)
                assert all(all(r[key]==v for key,v in p.items()) for r,p in zip(records,panel))
                path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            rows=list(map(json.loads,path.read_text().splitlines()))
            ranks[k]=(sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),-np.mean([r['time_s'] for r in rows]))
            print(args.phase,k,arm,ranks[k],flush=True)
        if args.phase=='dev':
            (OUT/'dev_selection.json').write_text(json.dumps(dict(strength=max(ranks,key=ranks.get),dev=ranks,
                confirm='same 768 paired routes as tracker experiment; secondary comparison; no reselection')))
if __name__=='__main__':
    main()
