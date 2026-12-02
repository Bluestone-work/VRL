"""Fitted finite-horizon action advantages from matched simulated single-cluster actions."""
import argparse
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from marl.v3.navigation_controls import OBS_SIZE
from scripts.v3.single_encounters import DEST, SINGLE, TEAMS, HORIZON, read, write, run, prior
from scripts.v3.encounter_returns import scene

MARGINS=(.10,.35,.75)
SEEDS=(41,73,101)


def features(h):
    obs=h[:,-1,:OBS_SIZE]
    choices=h[:,-1,OBS_SIZE:].reshape(-1,12,8)
    score=choices[:,:,3]-2.*torch.relu(.16-choices[:,:,4])-4.*torch.relu(.32-choices[:,:,5])-.05*choices[:,:,6]
    baseline=score.argmax(-1)
    ref=choices[torch.arange(len(h)),baseline,None,:]
    movement=choices[:,:,:3]
    ray=obs[:,13:21]
    xyz=movement.unbind(dim=-1)
    x,y,z=xyz
    ray_moves=torch.stack((x,-x,y,-y,x,-x,z,-z),dim=-1)
    slots=obs[:,21:56].reshape(-1,5,7)
    # Current and recent visible encounter geometry. No physical labels enter here.
    first=slots[:,0]
    goal=nn.functional.normalize(obs[:,:3],dim=-1)
    goal_len=obs[:,:3].norm(dim=-1,keepdim=True).clamp(max=5.)
    history=h[:,:,:OBS_SIZE]
    summary=torch.cat([goal,goal_len,obs[:,3:13],ray,first,
                       history[:,:,3:6].mean(1),history[:,:,21].amax(1,keepdim=True)],dim=1)
    alignment=(movement*first[:,None,1:4]).sum(-1,keepdim=True)
    return torch.cat((choices,choices-ref,ray[:,None]-ray_moves,alignment,
                      summary[:,None].expand(-1,12,-1)),dim=-1).clamp(-6.,6.),baseline


class ActionReturn(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x,baseline):
        q=self.layers(x).squeeze(-1)
        return q-q.gather(1,baseline[:,None])


def fit():
    anchors=read(DEST/'train_windows.jsonl')
    assert all(a['split']=='train' for a in anchors)
    dataset=np.load(DEST/'train_returns.npz')
    x,base=features(torch.from_numpy(dataset['histories']))
    assert np.array_equal(base.numpy(),[a['baseline_action'] for a in anchors])
    scores=torch.from_numpy(dataset['scores']).float()
    returns=(scores-scores.gather(1,base[:,None])).clamp(-12.,12.)
    groups=np.array([a['task'] for a in anchors])
    tasks=np.unique(groups)
    log=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        # Bootstrap by anatomy instance, keeping all 12 outcomes of a state together.
        bag=rng.choice(tasks,len(tasks),replace=True)
        ix=np.concatenate([np.flatnonzero(groups==task) for task in bag])
        net=ActionReturn(x.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        start=nn.utils.parameters_to_vector(net.parameters()).detach().clone()
        for step in range(900):
            subset=rng.choice(ix,32,replace=True)
            pred=net(x[subset],base[subset])
            truth=returns[subset]
            regression=nn.functional.smooth_l1_loss(pred,truth,reduction='none')
            loss=(regression*(1.+(truth.abs()>.8))).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
        with torch.no_grad():
            mae=float((net(x[ix],base[ix])-returns[ix]).abs().mean())
            change=float((nn.utils.parameters_to_vector(net.parameters())-start).norm())
        torch.save(dict(width=x.shape[-1],state=net.state_dict()),DEST/f'encounter_q_{seed}.pt')
        log.append(dict(seed=seed,updates=900,distinct_train_tasks=len(set(bag)),windows=len(ix),
                        training_mae=mae,weight_delta_l2=change))
    write(DEST/'fit.jsonl',log)


@lru_cache(maxsize=1)
def ensemble():
    nets=[]
    for seed in SEEDS:
        ck=torch.load(DEST/f'encounter_q_{seed}.pt',weights_only=True)
        net=ActionReturn(ck['width'])
        net.load_state_dict(ck['state'])
        nets.append(net.eval())
    return nets


def fit_contact():
    anchors=read(DEST/'train_windows.jsonl')
    assert all(a['split']=='train' for a in anchors)
    x,_=features(torch.from_numpy(np.load(DEST/'train_returns.npz')['histories']))
    truth=np.full(x.shape[:2],np.nan,dtype=np.float32)
    for r in read(DEST/'counterfactual_returns.jsonl'):
        truth[r['window'],r['action']]=r['contact']
    assert np.isfinite(truth).all()
    target=torch.from_numpy(truth)
    names=np.asarray([a['task'] for a in anchors])
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        group=rng.choice(np.unique(names),len(np.unique(names)),replace=True)
        pool=np.concatenate([np.flatnonzero(names==v) for v in group])
        net=ActionReturn(x.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
        for _ in range(800):
            ix=rng.choice(pool,32)
            logits=net.layers(x[ix]).squeeze(-1)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,target[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(dict(width=x.shape[-1],state=net.state_dict()),DEST/f'contact_{seed}.pt')


@lru_cache(maxsize=1)
def contact_models():
    nets=[]
    for s in SEEDS:
        ck=torch.load(DEST/f'contact_{s}.pt',weights_only=True)
        net=ActionReturn(ck['width'])
        net.load_state_dict(ck['state'])
        nets.append(net.eval())
    return nets


class Policy:
    def __init__(self,mode,margin=0.):
        self.mode=mode
        self.margin=margin
        self.overrides=0
        self.control_step=0
        self.last_override=-HORIZON

    def __call__(self,h,mask):
        raw=prior()(h,mask)
        if self.mode=='prior':
            return raw
        if self.mode in ('guarded','contact'):
            if self.control_step - self.last_override < HORIZON:
                return raw
            obs=h[0,-1,:OBS_SIZE]
            choices=h[0,-1,OBS_SIZE:].reshape(12,8)
            chosen=choices[raw.argmax().item()]
            unit_goal=nn.functional.normalize(obs[:3],dim=0)
            slow=obs[9:12].all() and torch.dot(obs[3:6],unit_goal)<.05
            visible=obs[21:56:7].any() and chosen[5]<.45
            if not (slow or visible or chosen[4]<.20):
                return raw
        x,base=features(h)
        predicted=torch.stack([net(x,base) for net in ensemble()])
        conservative=predicted.mean(0)-predicted.std(0,unbiased=False)
        if self.mode=='contact':
            prob=torch.stack([net.layers(x).squeeze(-1).sigmoid() for net in contact_models()])
            reduction=prob-prob.gather(2,base.reshape(1,1,1).expand(len(prob),-1,-1))
            reliable=-reduction.mean(0)-reduction.std(0,unbiased=False)
            if prob.mean(0)[0,base.item()]<.45:
                return raw
            allowed=(reliable>=self.margin) & (conservative>0.)
            if not allowed.any():
                return raw
            conservative=conservative.masked_fill(~allowed,-1.e8)
        value,action=conservative.max(1)
        if self.mode!='contact' and value.item()<=self.margin:
            return raw
        self.overrides+=int(action.item()!=base.item())
        self.last_override=self.control_step
        return conservative


def evaluate(job):
    anchor,mode,margin,prefix=job
    policy=Policy(mode,margin)
    row=scene(anchor)
    common=anchor if prefix=='encounter' else None
    res,states,data,h=run(row,anchor['team'],anchor['flow'],anchor=common,policy=policy)
    if mode=='prior':
        assert res['safe']==anchor['safe'] and res['success']==anchor['success'] and res['wall_s']==anchor['wall_s']
        assert states[anchor['index']]==(anchor['step'],anchor['digest'],anchor['baseline_action'])
    local={}
    if common:
        w=data[anchor['step']:anchor['step']+HORIZON]
        local=dict(particle_seen_now=bool(h[-1,21:56:7].any()),
                   particle_seen_history=bool(h[:,21:56:7].any()),window_contact=bool(w[:,1].sum() or w[:,2].sum() or w[:,5].sum()),
                   window_progress=float(anchor['start_geo']-w[-1,0]),window_steps=len(w))
    return dict(task=anchor['task'],team=anchor['team'],flow=anchor['flow'],variant=anchor['variant'],
                kind=anchor['kind'],phase=prefix,mode=mode,margin=margin,overrides=policy.overrides,
                baseline_safe=anchor['safe'],baseline_success=anchor['success'],**local,
                **{k:res[k] for k in ('safe','success','wall_s','particle_events','time_s','lost')})


def test_grid(pool,split,modes,suffix=""):
    anchors=read(DEST/f'{split}_anchors.jsonl')
    jobs=[(a,m,v,phase) for m,v in modes for a in anchors for phase in
          (('encounter',) if m=='prior' else ('encounter','release'))]
    out=[]
    with (DEST/f'{split}{suffix}_results.jsonl').open('w') as f:
        for r in pool.imap_unordered(evaluate,jobs,chunksize=2):
            f.write(json.dumps(r)+'\n')
            out.append(r)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=20)
    stages=parser.add_mutually_exclusive_group()
    stages.add_argument('--guarded-validation',action='store_true')
    stages.add_argument('--contact-validation',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.contact_validation:
        fit_contact()
    elif not args.guarded_validation:
        fit()
    with get_context('fork').Pool(args.workers) as pool:
        if args.contact_validation:
            test_grid(pool,'validation',[('contact',m) for m in (.20,.45)],suffix='_contact')
        elif args.guarded_validation:
            test_grid(pool,'validation',[('guarded',m) for m in MARGINS],suffix='_guarded')
        else:
            test_grid(pool,'validation',[('prior',0.),*(('learned',x) for x in MARGINS)])
