"""Camera-only expert options and replay for a learned local world model."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import run_camera_rl_six as prior

v, sim, exp = prior.v, prior.sim, prior.exp
cam = sim.cam
OUT = sim.OUT / 'expert_world_model'
QR = v.OUT / 'quantile/actor.pt'
PPO = sim.OUT / 'visual_surrogate_ppo/online_6.pt'
ARMS = ('qr','mix','ppo')
TERMINAL = ('continue','success','collision','timeout','lost')
WIDTH = 54


def qr_scores(feature):
    q,_ = v.frozen('quantile',str(QR))(torch.from_numpy(feature))
    scores=q.reshape(4,25).sort(1).values[:,:8].mean(1).numpy()
    best=int(scores.argmax())
    return best if scores[best]-scores[1]>.10 else 1, scores


class CameraController:
    def __init__(self, chooser, *, ppo_weights=(0., .5, 1.)):
        self.weights = tuple(ppo_weights)
        if not self.weights or not all(0 <= w <= 1 for w in self.weights):
            raise ValueError("PPO blend weights must be in [0, 1]")
        self.history_codes = np.eye(len(self.weights) + 1, dtype=np.float32)
        self.chooser=chooser
        self.steering=exp.Steering(cam.PRIOR)
        self.goal=None
        self.last_distance=None
        self.rate=.8
        self.stall=0
        self.hold=0
        self.qr_option=0
        self.option=0
        self.previous=None
        self.count=0
        self.option_counts=np.zeros(len(self.weights),dtype=int)
        self.switches=0

    @torch.inference_mode()
    def transform(self,obs,moves,masks,pos,goal):
        options=self.steering.transform(obs,moves,masks,pos,goal)
        base=options[cam.visual_choice(obs,options)]
        image,state=cam.observe(obs,masks,base,self.steering.drift)
        limit=max(.78,np.linalg.norm(base))
        def actor(path):
            mu,_=cam.network(str(path))(torch.from_numpy(image[None]),torch.from_numpy(state[None]))
            return cam.limited(base+mu.numpy()[0],limit)
        passage,parent,ppo=actor(sim.PASSAGE),actor(sim.PARENT),actor(PPO)
        refs,optical,_=sim.references(obs,masks,base,self.steering.drift,passage,parent)
        d=np.linalg.norm(obs[:3])
        new_goal=self.goal is None or not np.array_equal(goal,self.goal)
        if new_goal:
            self.goal,self.last_distance,self.rate,self.stall=goal.copy(),None,.8,0
        measured=bool(obs[9:12].all())
        if measured and self.last_distance is not None:
            self.rate=.5*self.rate+.5*np.clip((self.last_distance-d)/.5,-2.,2.)
            self.stall=self.stall+1 if self.rate<.20 else 0
        self.last_distance=d if measured else None
        if new_goal or self.hold==0:
            feature=np.r_[optical,self.rate,min(self.stall/6,1.),float(new_goal),
                          np.linalg.norm(obs[6:9]),np.linalg.norm(obs[3:6])].astype(np.float32)
            self.qr_option,scores=qr_scores(feature)
            qr=refs[self.qr_option]
            x=np.r_[feature,qr,ppo,ppo-qr,np.linalg.norm(ppo-qr),scores-scores.mean()].astype(np.float32)
            assert len(x)==WIDTH
            previous_action=self.option if self.previous is not None else len(self.weights)
            observation=np.r_[x,self.previous if self.previous is not None else x,self.history_codes[previous_action]]
            action=self.chooser(observation)
            self.switches+=int(self.previous is not None and action!=self.option)
            self.previous,self.option,self.hold=x,action,4
            self.option_counts[action]+=1
        self.hold-=1
        self.count+=1
        qr=refs[self.qr_option]
        weight = self.weights[self.option]
        if weight == .5:
            ref = .5 * (qr + ppo)
        elif weight == 0 or weight == 1:
            ref = qr if weight == 0 else ppo
        else:
            ref = (1 - weight) * qr + weight * ppo
        return np.broadcast_to(ref,moves.shape)


def rollout(job):
    index,split,arm,chooser_config=job
    train=arm=='explore'
    if train and split!='train':
        raise ValueError('Training-only labels requested outside training.')
    row,team,flow=exp.nav.random_route(index,split)
    i=int(team[-1])
    geo=float(row['length_mm'][i])
    elapsed=near=0.
    observations,actions,measurements=[],[],[]
    rng=np.random.default_rng([278603,index])
    prev_action=0

    def choose(x):
        nonlocal prev_action
        if train:
            # Uniform marginal support for each option; persistent exploratory blocks
            # occasionally follow a single expert to collect its on-policy states.
            if not actions or rng.random()<.58:
                prev_action=int(rng.integers(3))
            observations.append(x)
            measurements.append((geo,elapsed,near))
            actions.append(prev_action)
            return prev_action
        if arm in ARMS:
            return ARMS.index(arm)
        from scripts.v3.camera_world_model import select_action
        return select_action(x,arm,chooser_config)

    def physics(env,info,dist,velocity):
        nonlocal geo,elapsed,near
        geo,elapsed=float(dist[i]),float(env.elapsed_s)
        _,radius,radial,_=env.transport.coordinates(env.positions_mm[i:i+1],env.edges[i:i+1],env.solution)
        gap=float(radius[0]-radial[0]-env.body_radius[i])
        near+=max(0.,.22-gap)/.22*float(info['step_duration_s'])

    policy=CameraController(choose)
    result,_,_=exp.nav.episode(row,flow,team,'rule',12,None,exp.nav.SEED+index,
                               first_contact_ends=True,image_guidance='forks',active_speed_mm_s=1.50,
                               candidate_transform=policy.transform,on_physics=physics if train else None)
    ending=result['ending']
    assert result['safe']==(ending=='success') and ending in TERMINAL[1:]
    record=dict(index=index,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
                target=row['targets'][i],flow=flow,ending=ending,actual_s=result['elapsed_s'],time_s=result['time_s'],
                decisions=policy.count,options=policy.option_counts.tolist(),switches=policy.switches)
    if not train:
        return record,{}
    x=np.stack(observations)
    steps=np.diff(np.array(measurements+[(geo,elapsed,near)]),axis=0)
    if not (steps[:,1]>0).all():
        raise ValueError('Empty option in replay')
    dense=-.40*steps[:,0]-.035*steps[:,1]-.50*steps[:,2]
    event=np.zeros(len(x),dtype=np.int64)
    event[-1]=TERMINAL.index(ending)
    return record,dict(x=x,a=np.array(actions),dense=dense.astype('f'),duration=steps[:,1].astype('f'),
                       next=np.concatenate((x[1:],x[-1:])),event=event,route=np.full(len(x),index))


def collect():
    cam.single_thread()
    OUT.mkdir(exist_ok=True)
    cases=exp.load(sim.OUT/'cohorts.json')['train']
    cam.fix_json(OUT/'collection.json',dict(source=cam.digest(__file__),cohorts=cam.digest(sim.OUT/'cohorts.json'),
                 options=ARMS,qr=cam.digest(QR),ppo=cam.digest(PPO),routes=len(cases),seed=278603))
    assert cam.digest(QR)==exp.load(v.OUT/'quantile/selection.json')['sha256']
    assert cam.digest(PPO)==exp.load(PPO.parent/'online_selection.json')['sha256']
    with ProcessPoolExecutor(max_workers=19,initializer=cam.single_thread) as pool:
        for start in range(0,len(cases),128):
            sub=cases[start:start+128]
            path=OUT/f'replay_{start:04d}.npz'
            if path.exists():
                prior.old.checked(exp.load(path.with_suffix('.json')),sub)
                continue
            runs=list(pool.map(rollout,[(r['index'],'train','explore',None) for r in sub],chunksize=1))
            recs=prior.old.checked([r for r,_ in runs],sub)
            exp.save(path.with_suffix('.json'),recs)
            with path.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream,**{k:np.concatenate([d[k] for _,d in runs]) for k in runs[0][1]})
            path.with_suffix('.tmp').replace(path)
            print('collected',start+len(sub),flush=True)


if __name__=='__main__':
    collect()
