"""Evaluate a learned 12-action policy with camera-based centering and lateral recovery primitives."""
from collections import deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import argparse
import copy
import json
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_lumen_tracking as lumen
from scripts.v3 import visual_escape_navigation as exp
from marl.v3.waypoint_dqn import bounded

OUT=exp.nav.OUT/'visual_flow_recovery'
F=12


class Recovery:
    def __init__(self,strength,ratio):
        self.tracker=lumen.LumenTracking(strength)
        self.ratio=ratio
        self.goal=None
        self.hist=deque()
        self.phase=0
        self.stamp=None
        self.action=0
        self.decisions=self.recovery_actions=0

    def observe_motion(self,pos,goal,now,stamp,valid):
        d=np.linalg.norm(goal-pos)
        if self.goal is None or np.linalg.norm(self.goal-goal)>.01:
            anchor=pos if self.goal is None else self.goal
            self.axis=(goal-anchor)/max(np.linalg.norm(goal-anchor),1e-7)
            normal=np.eye(3)[np.argmin(abs(self.axis))]
            normal-=self.axis*np.dot(self.axis,normal)
            normal/=max(np.linalg.norm(normal),1e-7)
            second=np.cross(self.axis,normal)
            theta=np.arange(8)*np.pi/4
            self.sides=np.outer(np.cos(theta),normal)+np.outer(np.sin(theta),second)
            self.phase=0
            self.hist.clear()
            self.goal=goal.copy()
        if valid and self.stamp!=stamp:
            self.hist.append((now,d));self.stamp=stamp
            while len(self.hist)>1 and now-self.hist[1][0]>2.:
                self.hist.popleft()
        if self.phase==0 and self.hist and now-self.hist[0][0]>=2 and self.hist[0][1]-d<.16 and d<9.:
            self.phase=1;self.entry=pos.copy();self.lane=0
        if self.phase:
            side=np.dot(pos-self.entry,self.sides[self.lane])
            axial=np.dot(pos-goal,self.axis)
            if self.phase==1 and axial>max(.4,self.ratio*side):
                self.phase=2
            elif self.phase==2 and side<.18:
                self.phase=0;self.hist.clear()

    def features(self,obs,moves,masks,pos,now):
        self.tracker.observe(obs,moves,masks,pos,now)
        self.observe_motion(pos,pos+obs[:3],now,round(now-obs[12],3),obs[9:12].all())
        distance=np.linalg.norm(obs[:3])
        s=np.zeros((12,F),np.float32)
        s[:,0]=np.linalg.norm(moves-moves[0],axis=1)
        pred=.68*moves
        for j,axes in enumerate(((0,1),(0,2))):
            projections=pred[:,axes]
            signed=projections[:,[0,0,1,1]]*[1,-1,1,-1]
            s[:,1]+=np.maximum(signed+.12-obs[13+4*j:17+4*j],0).max(1)
        for slot in obs[21:56].reshape(-1,7):
            if slot[0]:
                rel=pred-.5*(slot[4:]+obs[3:6])
                frac=np.clip((rel@slot[1:4])/np.maximum((rel*rel).sum(1),1e-7),0,1)
                gap=np.linalg.norm(slot[1:4]-frac[:,None]*rel,axis=1)
                s[:,2]=np.maximum(s[:,2],np.maximum(.36-gap,0))
        s[:,3]=float(self.phase>0)
        s[3:11,4]=1
        if self.phase:
            s[3:11,5]=self.sides@self.sides[self.lane]
        s[:,6]=self.phase/2
        s[:,7]=min(distance,5.)/5.
        s[:,8]=np.clip(np.dot(obs[3:6],self.axis),-2.,2.)
        s[:,9]=np.minimum(obs[13:21].min(),1.6)
        s[:,10]=self.tracker.seen/2.
        s[:,11]=moves@self.tracker.offset
        return s.ravel()

    def choose(self,t,i,h,action,k):
        self.action=action
        self.decisions+=1
        if self.phase and 3<=action<11:
            self.recovery_actions+=1
            if self.phase==1:
                self.lane=action-3

    def servo(self,pos,vel,seen,cmd,goal,ref,offset,now,stamp,speed):
        self.observe_motion(pos,goal,now,round(stamp,3),seen.all())
        nominal=self.tracker.control(pos,vel,seen,cmd,goal,ref,offset,now,stamp,speed)
        if not self.phase or not 3<=self.action<11:
            return nominal
        direction=self.sides[self.action-3]
        if self.phase==2:
            return bounded(-direction+.8*self.axis)
        return bounded(self.axis+np.clip(.5*(.44-np.dot(vel,self.axis)),-.06,.65)*direction)


class Q(nn.Module):
    def __init__(self):
        super().__init__()
        self.value=nn.Sequential(nn.Linear(2*F,32),nn.SiLU(),nn.Linear(32,1))
        self.adv=nn.Sequential(nn.Linear(2*F,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.adv[-1].weight);nn.init.zeros_(self.adv[-1].bias)

    def forward(self,h,mask):
        x=h[:,-1].reshape(-1,12,F)
        z=torch.cat((x,h[:,0].reshape(-1,12,F)),dim=-1)
        normal=-.6*x[:,:,0]-2*x[:,:,1]-3*x[:,:,2]
        recovery=x[:,:,4]*(.25+.22*x[:,:,5])-3*x[:,:,2]
        prior=(1-x[:,:,3])*normal+x[:,:,3]*recovery
        adv=prior+.30*torch.tanh(self.adv(z).squeeze(-1))
        return (self.value(z[:,0])+adv-adv.mean(1,keepdim=True)).masked_fill(~mask,-1e8)


@lru_cache(maxsize=5)
def net_at(path):
    net=Q()
    if path:
        net.load_state_dict(torch.load(OUT/path,weights_only=True))
    return net.eval()


def job(args):
    j,split,strength,ratio,arm,path,eps=args
    row,team,flow=exp.nav.random_route(j,split)
    tracker=Recovery(strength,ratio)
    stock=arm=='stock_rule'
    rule=arm in ('stock_rule','lumen_rule','matched_rule')
    # Lumen-rule keeps the original 12 motion primitives. Matched-rule chooses
    # with Euclidean pursuit on the same 12 labels and state-dependent decoder.
    def observe(obs,moves,masks,pos,now):
        return tracker.features(obs,moves,masks,pos,now)
    r,tr,_=exp.nav.episode(row,flow,team,'rule' if rule else 'dqn',12,None if rule else net_at(path),
        exp.nav.SEED+j,first_contact_ends=True,training=split=='train',epsilon=eps,
        visual_features=None if stock else observe,on_decision=None if stock else tracker.choose,
        visual_servo=None if stock else (tracker.tracker.control if arm=='lumen_rule' else tracker.servo))
    i=int(team[-1])
    return dict(index=j,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],
                start=row['starts'][i],target=row['targets'][i],flow=flow,ending=r['ending'],safe=r['safe'],
                time_s=r['time_s'],arrival_s=r['arrival_s'][i],actions=r['action_counts'][i],
                recovery_actions=tracker.recovery_actions),tr


def evaluate(pool,panel,group,strength,ratio,arm,path=''):
    file=OUT/f'{group}_{ratio}_{arm}_{Path(path).stem}.jsonl'
    if not file.exists():
        rows=[r for r,_ in pool.imap(job,[(p['index'],'test',strength,ratio,arm,path,0) for p in panel],chunksize=2)]
        assert all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,panel))
        file.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows=list(map(json.loads,file.read_text().splitlines()))
    rank=(sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),-np.mean([r['time_s'] for r in rows]))
    print(group,ratio,arm,path,rank,flush=True)
    return rank


def prepare(pool):
    file=OUT/'panels.json'
    if file.exists():
        return json.loads(file.read_text())
    # Exclude historical panels and all three prospective comparison cohorts.
    old=sum((list(x) for x in exp.get_panels()),[])+json.loads((exp.nav.OUT/'flow_observations/new_routes.json').read_text())
    for src in ['visual_escape','visual_corridor','visual_servo']:
        data=json.loads((exp.nav.OUT/src/'panels.json').read_text())
        old+=data['dev']+data['confirm']
    key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
    used={key(r) for r in old}; seeds={int(r['scene_seed']) for r in old}
    new=[];j=150000
    while len(new)<768:
        for r in pool.map(exp.route_info,range(j,j+160),chunksize=4):
            if key(r) not in used and r['scene_seed'] not in seeds and len(new)<768:
                new.append(r);used.add(key(r));seeds.add(r['scene_seed'])
        j+=160
    panel=dict(dev=data['dev'],confirm=new)
    file.write_text(json.dumps(panel))
    return panel


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--episodes',type=int,default=1536)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(804)
    rng=np.random.default_rng(804)
    OUT.mkdir(exist_ok=True)
    # Fix the silhouette control gain using the first working optical tracker.
    strength=.7
    with get_context('fork').Pool(args.workers) as pool:
        p=prepare(pool)
        ranks={ratio:evaluate(pool,p['dev'],'dev',strength,ratio,'prior') for ratio in [.5,1.5]}
        ratio=max(ranks,key=ranks.get)
        model=Q();target=copy.deepcopy(model)
        opt=torch.optim.Adam(model.parameters(),lr=.00055)
        replay=deque(maxlen=4800)
        for k in range(0,args.episodes,32):
            path=f'at_{k}.pt'
            torch.save(model.state_dict(),OUT/path)
            eps=max(.025,.12*(1-k/args.episodes))
            jobs=[(36000+j,'train',strength,ratio,'dqn',path,eps) for j in range(k,k+32)]
            with (OUT/'training.jsonl').open('a') as out:
                for r,tr in pool.imap(job,jobs,chunksize=1):
                    out.write(json.dumps(r)+'\n');replay.extend(tr)
            exp.nav.update(model,target,opt,replay,rng,80)
        torch.save(model.state_dict(),OUT/f'at_{args.episodes}.pt')
        keys=[f'at_{k}.pt' for k in [args.episodes//4,args.episodes//2,args.episodes]]
        ranks={k:evaluate(pool,p['dev'],'dev',strength,ratio,'dqn',k) for k in keys}
        best=max(ranks,key=ranks.get)
        (OUT/'selection.json').write_text(json.dumps(dict(strength=strength,ratio=ratio,trained=best,dev=ranks,
          primary='trained vs original local geometry rule, safe arrival; paired two-sided exact McNemar',
          controls=['identical prior with zero learned residual','geometry rule with optical tracker and same motion decoder',
                    'geometry rule with optical tracker only'])))
        for arm in ['stock_rule','dqn','prior','lumen_rule','matched_rule']:
            evaluate(pool,p['confirm'],'confirm',strength,ratio,arm,best if arm=='dqn' else '')

if __name__=='__main__':
    main()
