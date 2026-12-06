"""Long paired DQN runs on the original action interface with training-only failure mining."""
from collections import Counter, deque
import copy
import csv
from functools import lru_cache
import json
import os
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import direct_optical_dqn as optical
from marl.v3 import center_camera_dqn as centered
from marl.v3.navigation_controls import visual_choice
from marl.v3.direct_waypoint_q import (DirectWaypointInputs, DirectWaypointQ, NextStageInputs,
                                        DIRECT_ARMS, LOOKAHEAD_ARMS, IMAGE_ARMS, direct_model, image_guided_moves)
from marl.v3.local_camera import RAYS, VIEW_AXES

nav=optical.exp.nav
# The historical experiment keeps its original output and ideal silhouette
# input.  The camera-only run is opt-in so its checkpoints cannot overwrite
# those results.
CAMERA_ONLY = os.environ.get('RISK_CAMERA_ONLY', '0') == '1'
CAMERA_TAG = os.environ.get('RISK_CAMERA_TAG', 'camera_risk')
OUT=nav.OUT/(f'overnight_interventions_{CAMERA_TAG}' if CAMERA_ONLY else 'overnight_interventions')
ARMS=('optical','risk_camera') if CAMERA_ONLY else ('optical','risk_aware')
BATCH=40
BUDGET=int(os.environ.get('RISK_CAMERA_BUDGET', '10000')) if CAMERA_ONLY else 10000
WIDTH=15


def save_text(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(data)
    tmp.replace(path)


def save_json(path,value):
    save_text(path,json.dumps(value,ensure_ascii=False,indent=1))


def status(message):
    save_text(OUT/'STATUS.md',f"# 单团 12 动作 Double-DQN 长训\n\n{time.strftime('%Y-%m-%d %H:%M:%S %z')}　{message}\n")
    print(message,flush=True)


class Inputs(optical.Optics):
    def __init__(self):
        super().__init__()
        self.recent=deque()
        self.rule=0
        self.changes=0

    def __call__(self,obs,moves,masks,pos,now):
        goal=pos+obs[:3]
        if self.goal is None or np.linalg.norm(goal-self.goal)>.01:
            self.recent.clear()
        x=super().__call__(obs,moves,masks,pos,now).reshape(12,optical.WIDTH)
        self.rule=visual_choice(obs,moves)
        vectors=4.*moves-.15*obs[3:6]
        vectors/=np.maximum(1.,np.linalg.norm(vectors,axis=1,keepdims=True))
        dist=np.linalg.norm(obs[:3])
        self.recent.append((now,dist))
        while len(self.recent)>1 and now-self.recent[1][0]>=2.:
            self.recent.popleft()
        elapsed=now-self.recent[0][0]
        speed=(self.recent[0][1]-dist)/max(elapsed,.1) if elapsed>=1. else .8
        rays=obs[13:21]
        # These quantities are all computed from the delayed biplane camera
        # estimate.  In particular, rays come from thresholded noisy frames,
        # and particles in x[:, 6] come from the image detector and tracker.
        edge=np.zeros(12, dtype=np.float32)
        for j,axes in enumerate(VIEW_AXES):
            projection=vectors[:,axes] @ RAYS.T
            over=np.maximum(projection+.10-rays[4*j:4*j+4],0.).max(axis=1)
            edge=np.maximum(edge,np.clip(over/.35,0.,1.))
        particle=np.clip(x[:,6]/.36,0.,1.)
        frame_quality=float(obs[9:12].all())*np.exp(-float(obs[12])/.20)
        uncertainty=np.full(12,1.-frame_quality,dtype=np.float32)
        stalled=np.full(12,np.clip((.32-speed)/.32,0.,1.),dtype=np.float32)
        # A per-action risk score lets the network trade progress against a
        # measured wall/particle hazard instead of disabling the whole prior
        # when one candidate is unsafe.
        risk=np.clip(.50*edge+.35*particle+.10*uncertainty+.05*stalled,0.,1.)
        rule=np.zeros(12);rule[self.rule]=1
        extra=np.column_stack((rule,risk,edge,particle,uncertainty,stalled))
        return np.column_stack((x,extra)).astype('float32').ravel()

    def decided(self,t,i,h,a,k):
        self.changes+=int(a!=self.rule)
        super().decided(t,i,h,a,k)


class Q(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.risk_aware=arm in ('risk_aware','risk_camera')
        self.camera_risk=arm=='risk_camera'
        self.optical=nn.Linear(optical.WIDTH,1,bias=False)
        if CAMERA_ONLY:
            # Strict camera-only training starts without the ideal-silhouette
            # teacher used by the historical optical arm.
            nn.init.zeros_(self.optical.weight)
        else:
            original=torch.load(optical.OUT/'at_0.pt',weights_only=True)
            self.optical.weight.data.copy_(original['base.weight'])
            self.optical.requires_grad_(False)
        self.adv=nn.Sequential(nn.Linear(WIDTH*2,48),nn.SiLU(),nn.Linear(48,1))
        self.value=nn.Sequential(nn.Linear(WIDTH*2,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.adv[-1].weight);nn.init.zeros_(self.adv[-1].bias)

    def forward(self,h,mask):
        x=h[:,-1].reshape(-1,12,WIDTH)
        z=torch.cat((x,h[:,0].reshape(-1,12,WIDTH)),dim=-1)
        prior=self.optical(x[:,:,:optical.WIDTH]).squeeze(-1)
        correction=.5*torch.tanh(self.adv(z).squeeze(-1))
        if self.camera_risk:
            # Camera-only risk is candidate-specific.  The learned correction
            # can still choose a risky action when progress justifies it, but
            # must pay an explicit value penalty for the measured hazard.
            advantage=prior+correction-.65*x[:,:,10]
        else:
            quiet=1-x[:,:,10] if self.risk_aware else 0.
            advantage=prior+correction+.26*quiet*x[:,:,9]
        q=self.value(z[:,0])+advantage-advantage.mean(1,keepdim=True)
        return q.masked_fill(~mask,-1e8)


@lru_cache(maxsize=4)
def load_net(arm,path):
    net=centered.CameraQ(arm) if arm in centered.ARMS else direct_model(arm) if arm in DIRECT_ARMS else Q(arm)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()


def multi_step(transitions,ending,timeout=-10.,collision=-14.):
    terminal={'success':12.,'timeout':timeout,'collision':collision,'lost':collision}[ending]
    result=[]
    for j,(h,mask,act,*_) in enumerate(transitions):
        reward=0.; discount=1.
        for k in range(j,min(j+8,len(transitions))):
            _,_,_,r,next_h,next_mask,gamma=transitions[k]
            reward+=discount*(r+(terminal if k==len(transitions)-1 else 0.))
            discount*=gamma
        result.append((h,mask,act,reward,next_h,next_mask,discount))
    return result


def rollout(job, *, active_speed_mm_s=None, image_guidance=None):
    arm,j,split,path,epsilon,serial=job
    row,team,flow=nav.random_route(j,split);i=int(team[-1])
    rule=arm=='rule'
    camera=centered.CameraInputs(arm) if arm in centered.ARMS else None
    sensor=None if rule or camera is not None else Inputs() if arm not in DIRECT_ARMS else (
        NextStageInputs() if arm in LOOKAHEAD_ARMS else DirectWaypointInputs())
    training=split=='train' and not rule
    if CAMERA_ONLY:
        image_guidance='pursuit'
    r,tr,_=nav.episode(row,flow,team,'rule' if rule else 'dqn',12,None if rule else load_net(arm,path),
        nav.SEED+j+(serial*313 if training else 0),first_contact_ends=True,training=training,epsilon=epsilon,
        visual_features=sensor,on_decision=getattr(sensor,'decided',None),active_speed_mm_s=active_speed_mm_s,image_guidance=image_guidance,
        candidate_transform=image_guided_moves if arm in IMAGE_ARMS+centered.IMAGE else None,center_camera=camera)
    assert r['ending'] in ('success','timeout','collision','lost')
    record=dict(index=j,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
                target=row['targets'][i],flow=flow,ending=r['ending'],time_s=r['time_s'],
                wall=r['wall_s']>0,wall_s=float(r['wall_s']),particle=r['particle_events']>0 or r['particle_s']>0,
                decisions=sum(r['action_counts'][i]),changes=getattr(sensor,'changes',None) if sensor else 0)
    if camera is not None:
        for key in ('min_gap_mm','central_s','upstream_s','upstream_progress_mm','hold_drift_mm','final_route_mm','elapsed_s'):
            record[key]=r[key]
    if arm in DIRECT_ARMS or camera is not None:
        record['action_counts']=r['action_counts'][i]
    # Liveness arms price a timeout like a collision.
    timeout=-14. if arm in centered.LIVE else -10.
    collision=centered.SAFE_COLLISION_RETURN if arm in centered.SAFE else -14.
    return record,multi_step(tr,r['ending'],timeout,collision) if training else []


def manifest(pool):
    path=OUT/'panels.json'
    if path.exists():return json.loads(path.read_text())
    old=sum((list(v) for v in optical.exp.get_panels()),[])+json.loads((nav.OUT/'flow_observations/new_routes.json').read_text())
    for tag in ['visual_escape','visual_corridor','visual_servo','visual_flow_recovery','direct_optical_dqn','responsive_optical_dqn']:
        p=json.loads((nav.OUT/tag/'panels.json').read_text());old+=p['dev']+p['confirm']
    key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
    used={key(r) for r in old};seeds={int(r['scene_seed']) for r in old}
    panels={}
    for label,j,size in [('validation',260000,192),('confirm',280000,768)]:
        cases=[]
        while len(cases)<size:
            for r in pool.map(optical.exp.route_info,range(j,j+128),chunksize=2):
                if len(cases)<size and key(r) not in used and r['scene_seed'] not in seeds:
                    cases.append(r);used.add(key(r));seeds.add(r['scene_seed'])
            j+=128
        panels[label]=cases
    save_json(path,panels)
    return panels


def evaluate(pool,arm,path,panel,label):
    output=OUT/f'{label}_{arm}_{Path(path).stem}.json'
    if not output.exists():
        rows=[r for r,_ in pool.imap(rollout,[(arm,p['index'],'test',path,0.,0) for p in panel],chunksize=2)]
        assert all(all(r[k]==v for k,v in q.items()) for r,q in zip(rows,panel))
        save_json(output,rows)
    return json.loads(output.read_text())


def scores(arm,n,rule,rows):
    from scipy.stats import binomtest
    wins=sum(a['ending']!='success' and b['ending']=='success' for a,b in zip(rule,rows))
    losses=sum(a['ending']=='success' and b['ending']!='success' for a,b in zip(rule,rows))
    c=Counter(r['ending'] for r in rows)
    return dict(arm=arm,episodes=n,routes=len(rows),safe=c['success'],rule_safe=sum(r['ending']=='success' for r in rule),
                collision=c['collision'],timeout=c['timeout'],lost=c['lost'],wall=sum(r['wall'] for r in rows),
                particle=sum(r['particle'] for r in rows),rescued=wins,sacrificed=losses,
                rescued_timeouts=sum(a['ending']=='timeout' and b['ending']=='success' for a,b in zip(rule,rows)),
                rescued_collisions=sum(a['ending']=='collision' and b['ending']=='success' for a,b in zip(rule,rows)),
                mean_scored_s=float(np.mean([r['time_s'] for r in rows])),
                paired_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)


def table(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def validation_plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm]
        ax.plot([r['episodes'] for r in rr],[r['safe'] for r in rr],marker='o',label=arm)
    ax.axhline(rows[0]['rule_safe'],ls='--',color='gray',label='geometry rule')
    ax.set(xlabel='Training episodes per arm',ylabel='Safe arrivals / 192');ax.legend()
    fig.savefig(OUT/'validation.png',dpi=140);plt.close(fig)


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    (OUT/'batches').mkdir(exist_ok=True)
    if CAMERA_ONLY:
        save_json(OUT/'protocol.json',dict(
            experiment='camera_only_risk_weighted_dqn',
            arms=list(ARMS), budget=BUDGET, guidance='pursuit',
            camera_observables=['stereo_wall_rays','tracked_particle_relative_motion',
                                'frame_age_and_axis_validity','measured_goal_progress'],
            excluded=['ideal_binary_lumen_masks','simulator_wall_clearance',
                      'simulator_particle_positions','simulator_velocity']))
    status('加载训练状态与固定路线。')
    rng=np.random.default_rng(1130)
    nets={};targets={};opts={};buffers={}
    for a in ARMS:
        torch.manual_seed(1130);nets[a]=Q(a);targets[a]=copy.deepcopy(nets[a])
        opts[a]=torch.optim.Adam((p for p in nets[a].parameters() if p.requires_grad),lr=.0004)
        buffers[a]=deque(maxlen=6400)
    resume=OUT/'resume.pt'
    n=0;valid=[]
    if resume.exists():
        state=torch.load(resume,weights_only=False,map_location='cpu')
        n=state['n'];rng.bit_generator.state=state['rng'];valid=state['valid']
        for a in ARMS:
            nets[a].load_state_dict(state[a][0]);targets[a].load_state_dict(state[a][1])
            opts[a].load_state_dict(state[a][2]);buffers[a]=state[a][3]
        del state
    def save():
        data=dict(n=n,rng=rng.bit_generator.state,valid=valid)
        for a in ARMS:data[a]=(nets[a].state_dict(),targets[a].state_dict(),opts[a].state_dict(),buffers[a])
        nav.atomic_save(resume,data)
    def weights(a,k):
        path=OUT/f'{a}_{k}.pt';nav.atomic_save(path,nets[a].state_dict());return str(path)
    def validate(pool,panels):
        rule=evaluate(pool,'rule','',panels['validation'],'validation')
        for a in ARMS:
            ck=weights(a,n)
            rows=evaluate(pool,a,ck,panels['validation'],'validation')
            valid.append(scores(a,n,rule,rows))
        table(OUT/'validation.csv',valid);validation_plot(valid);save()
    with get_context('fork').Pool(18) as pool:
        panels=manifest(pool)
        if n and n%1000==0 and not any(r['episodes']==n for r in valid):
            validate(pool,panels)
        mines=OUT/'mined_rules.json'
        mined=json.loads(mines.read_text()) if mines.exists() else []
        while n<BUDGET:
            number=min(1536,(n//BATCH+1)*32)
            if len(mined)<number:
                jobs=[('rule',50000+k,'train','',0.,0) for k in range(len(mined),number)]
                mined.extend(r for r,_ in pool.imap(rollout,jobs,chunksize=2));save_json(mines,mined)
            # Use only mined records scheduled up to this batch on a restart.
            strata={k:[r['index'] for r in mined[:number] if r['ending']==k] for k in ('success','timeout','collision')}
            ids=[]
            for off in range(BATCH):
                group=('collision','timeout','success','success')[off%4]
                enrich=off<(24 if n>=8000 else 12)
                ids.append(int(rng.choice(strata[group])) if enrich and strata[group] else 80000+n+off)
            eps=max(.025,.13*(1-n/8000))
            jobs=[];records={a:[] for a in ARMS}
            for a in ARMS:
                ck=weights(a,n)
                jobs.extend((a,j,'train',ck,eps,n+i) for i,j in enumerate(ids))
            for job,(r,tr) in zip(jobs,pool.imap(rollout,jobs,chunksize=1)):
                a=job[0];records[a].append(r);buffers[a].extend(tr)
            for a in ARMS:
                nav.update(nets[a],targets[a],opts[a],buffers[a],rng,96)
            n+=BATCH
            save_json(OUT/'batches'/f'{n:05d}.json',records)
            if n==BATCH or n%200==0:save()
            status(f"两组各已完成 {n:,} / {BUDGET:,} 个训练回合，各完成 {n//BATCH*96:,} 次梯度更新。训练集已标注 {len(mined)} 条规则路线。")
            if n%1000==0:validate(pool,panels)
        if not valid or valid[-1]['episodes']!=BUDGET:validate(pool,panels)
        best={a:max((r for r in valid if r['arm']==a),key=lambda r:(r['safe'],-r['collision'],-r['mean_scored_s'],-r['episodes']))['episodes'] for a in ARMS}
        save_json(OUT/'selection.json',best)
        rule=evaluate(pool,'rule','',panels['confirm'],'confirm')
        final=[scores('rule',0,rule,rule)]
        for a,k in best.items():
            rows=evaluate(pool,a,str(OUT/f'{a}_{k}.pt'),panels['confirm'],'confirm')
            final.append(scores(a,k,rule,rows))
        table(OUT/'confirmation.csv',final)
        lines=['# 单团长训练确认结果','','每组训练 %d 个完整回合，在 192 条固定验证路线上选权重，再与原规则逐条比较 768 条预留路线。失败按路线时限计时。' % BUDGET,'',
               '|方案|选中回合|安全到达|首次碰撞|超时|失团|救回 / 丢失|平均计分秒数|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in final:lines.append(f"|{r['arm']}|{r['episodes']}|{r['safe']}/{r['routes']}|{r['collision']}|{r['timeout']}|{r['lost']}|{r['rescued']} / {r['sacrificed']}|{r['mean_scored_s']:.2f}|")
        save_text(OUT/'REPORT.md','\n'.join(lines)+'\n')
        status('训练、验证选型和独立配对确认均已完成。结果见 REPORT.md 和 confirmation.csv。')


if __name__=='__main__':
    run()
