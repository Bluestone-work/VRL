"""Train optical action values and execute them with the original, unmodified reference tracker."""
import argparse
import copy
import json
from collections import deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import visual_flow_recovery as recovery

exp=recovery.exp
OUT=exp.nav.OUT/'direct_optical_dqn'
WIDTH=9


def unit(v):
    return v/max(np.linalg.norm(v),1e-8)


class Optics:
    def __init__(self):
        self.anchor=self.goal=self.prev_time=None
        self.error=np.zeros(3)
        self.diff=np.zeros(3)
        self.features=None
        self.choices=None
        self.last_label=None

    def __call__(self,obs,moves,masks,pos,now):
        goal=pos+obs[:3]
        if self.goal is None or np.linalg.norm(self.goal-goal)>.01:
            self.anchor=pos.copy() if self.goal is None else self.goal.copy()
            self.goal=goal.copy()
            self.error.fill(0)
        else:
            self.error=np.clip(.60*self.error+self.diff,-.42,.42)
        axis=unit(goal-self.anchor)
        transverse=lambda x:x-axis*np.dot(axis,x)
        d=np.linalg.norm(obs[:3])
        mask_shift,seen=recovery.lumen.cross_section(masks,axis,min(.45,d))
        cross=-transverse(pos-self.anchor)
        vel=obs[3:6]
        desired=unit(obs[:3]-.06*vel)
        # Describe the direction sent early in each held reference. Reference length
        # and predicted hazard retain information lost when short/long both saturate.
        vectors=4.*moves-.15*vel
        vectors/=np.maximum(1.,np.linalg.norm(vectors,axis=1,keepdims=True))
        risk=np.zeros(12)
        pred=.68*moves
        for det in obs[21:56].reshape(-1,7):
            if det[0]:
                rel=pred-.5*(obs[3:6]+det[4:])
                u=np.clip((rel@det[1:4])/np.maximum((rel*rel).sum(1),1e-7),0,1)
                risk=np.maximum(risk,np.maximum(.36-np.linalg.norm(det[1:4]-u[:,None]*rel,axis=1),0))
        gate=np.clip((d-.18)/.6,0,1)
        cross=np.clip(cross/.45,-1,1)
        shift=gate*mask_shift
        side_vel=transverse(vel)
        kick=transverse(self.error)
        self.choices=vectors
        # Teacher only labels training transitions and the named optical reference
        # arm. The deployed DQN receives candidate features, no teacher logits.
        aim=desired+.48*cross+1.8*shift-.18*gate*float(seen>0)*side_vel
        self.base_aim=unit(aim)
        short=np.zeros(12);short[1]=1.;short[11]=1.
        self.last_label=vectors@unit(aim+.80*kick)-.095*short-2.8*risk
        x=np.column_stack((vectors@desired,vectors@cross,vectors@shift,
                           vectors@(gate*float(seen>0)*side_vel),vectors@kick,
                           short,risk,vectors@axis,np.full(12,min(d,3)/3.)))
        return x.astype('float32').ravel()

    def decided(self,t,i,h,a,k):
        self.diff=self.base_aim-self.choices[a]


class ActionQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Linear(WIDTH,1,bias=False)
        self.adv=nn.Sequential(nn.Linear(2*WIDTH,24),nn.SiLU(),nn.Linear(24,1))
        self.value=nn.Sequential(nn.Linear(2*WIDTH,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.adv[-1].weight);nn.init.zeros_(self.adv[-1].bias)

    def forward(self,h,mask):
        x=h[:,-1].reshape(-1,12,WIDTH)
        z=torch.cat((x,h[:,0].reshape(-1,12,WIDTH)),dim=-1)
        adv=self.base(x).squeeze(-1)+.09*torch.tanh(self.adv(z).squeeze(-1))
        return (self.value(z[:,0])+adv-adv.mean(1,keepdim=True)).masked_fill(~mask,-1e8)


@lru_cache(maxsize=5)
def net_at(path):
    net=ActionQ();net.load_state_dict(torch.load(OUT/path,weights_only=True))
    return net.eval()


class Teacher:
    def __init__(self,sensor):
        self.sensor=sensor
    def __call__(self,h,mask):
        return torch.from_numpy(self.sensor.last_label[None])


def job(args):
    j,split,mode,path,epsilon=args
    sensor=Optics()
    row,team,flow=exp.nav.random_route(j,split)
    net=Teacher(sensor) if mode in ('teacher','collect') else (net_at(path) if mode=='dqn' else None)
    fit_xx=np.zeros((WIDTH,WIDTH));fit_xy=np.zeros(WIDTH)
    def on_choice(t,i,h,a,k):
        sensor.decided(t,i,h,a,k)
        if mode=='collect':
            x=h[-1].reshape(12,WIDTH).astype(float)
            x=x-x.mean(0)
            y=sensor.last_label-sensor.last_label.mean()
            fit_xx[:]+=x.T@x;fit_xy[:]+=x.T@y
    r,tr,_=exp.nav.episode(row,flow,team,'rule' if net is None else 'dqn',12,net,exp.nav.SEED+j,
              first_contact_ends=True,training=split=='train' and mode=='dqn',epsilon=epsilon,
              visual_features=sensor if net else None,on_decision=on_choice if net else None)
    i=int(team[-1])
    record=dict(index=j,anatomy=row['task']['anatomy'],scene_seed=row['task']['seed'],flow=flow,
        start=row['starts'][i],target=row['targets'][i],ending=r['ending'],safe=r['safe'],
        time_s=r['time_s'],arrival_s=r['arrival_s'][i],actions=r['action_counts'][i])
    return record,(fit_xx,fit_xy) if mode=='collect' else tr


def evaluate(pool,panel,group,mode,path=''):
    result=OUT/f'{group}_{mode}_{Path(path).stem}.jsonl'
    if not result.exists():
        rows=[r for r,_ in pool.imap(job,[(p['index'],'test',mode,path,0) for p in panel],chunksize=2)]
        assert all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,panel))
        result.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows=exp.nav.read(result)
    score=(sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),-np.mean([r['time_s'] for r in rows]))
    print(group,mode,path,score,flush=True)
    return score


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(936)
    rng=np.random.default_rng(936)
    with get_context('fork').Pool(args.workers) as pool:
        manifest=OUT/'panels.json'
        if not manifest.exists():
            existing=sum((list(x) for x in exp.get_panels()),[])+json.loads((exp.nav.OUT/'flow_observations/new_routes.json').read_text())
            for tag in ['visual_escape','visual_corridor','visual_servo','visual_flow_recovery']:
                p=json.loads((exp.nav.OUT/tag/'panels.json').read_text())
                existing+=p['dev']+p['confirm']
            key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
            used={key(r) for r in existing};seeds={int(r['scene_seed']) for r in existing}
            cases=[];j=175000
            while len(cases)<512:
                for r in pool.map(exp.route_info,range(j,j+160),chunksize=4):
                    if len(cases)<512 and key(r) not in used and r['scene_seed'] not in seeds:
                        cases.append(r);used.add(key(r));seeds.add(r['scene_seed'])
                j+=160
            manifest.write_text(json.dumps(dict(dev=p['dev'],confirm=cases)))
        p=json.loads(manifest.read_text())
        fit_xx=np.eye(WIDTH)*.1;fit_xy=np.zeros(WIDTH)
        logs=[]
        for r,(xx,xy) in pool.imap(job,[(j,'train','collect','',0) for j in range(27000,27128)],chunksize=2):
            fit_xx+=xx;fit_xy+=xy;logs.append(r)
        (OUT/'distillation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in logs))
        net=ActionQ()
        with torch.no_grad():
            net.base.weight.copy_(torch.tensor(np.linalg.solve(fit_xx,fit_xy)[None]).float())
        # Protect the distilled action margins while TD learns a state-dependent correction.
        net.base.requires_grad_(False)
        target=copy.deepcopy(net);opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.0005)
        replay=deque(maxlen=4800)
        with (OUT/'training.jsonl').open('w') as log:
            for k in range(0,512,32):
                path=f'at_{k}.pt';exp.nav.atomic_save(OUT/path,net.state_dict())
                eps=max(.025,.12*(1-k/512))
                jobs=[(28000+j,'train','dqn',path,eps) for j in range(k,k+32)]
                for r,tr in pool.imap(job,jobs,chunksize=1):
                    log.write(json.dumps(r)+'\n');replay.extend(tr)
                log.flush();exp.nav.update(net,target,opt,replay,rng,80)
        exp.nav.atomic_save(OUT/'at_512.pt',net.state_dict())
        keys=['at_128.pt','at_256.pt','at_512.pt']
        ranks={k:evaluate(pool,p['dev'],'dev','dqn',k) for k in keys}
        best=max(ranks,key=ranks.get)
        (OUT/'selection.json').write_text(json.dumps(dict(trained=best,dev=ranks,
            primary='paired safety versus original rule at original action rate and with original servo',
            controls=['discrete optical teacher','fitted Q before TD updates']),indent=2))
        for arm,ck in [('rule',''),('dqn',best),('dqn','at_0.pt'),('teacher','')]:
            evaluate(pool,p['confirm'],'confirm',arm,ck)

if __name__=='__main__':
    main()
