"""Fit action-specific wall and route-outcome predictors using only two-view local observations."""
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from marl.v3.local_camera import ProjectedLumen
from marl.v3.navigation_controls import OBS_SIZE
from scripts.v3.build_wall_cases import DEST, ORIGINAL
from scripts.v3.single_encounters import HORIZON, read, write
from scripts.v3.learn_encounter_policy import features, Policy

SEEDS=(41,73,101)
SETS=('small_masks','expanded_rays','expanded_masks')


def mask_features(masks, h):
    """Distances in the local projected silhouettes along prospective motion; all lengths in mm."""
    h=np.asarray(h)
    obs=h[-1,:OBS_SIZE]
    choices=h[-1,OBS_SIZE:].reshape(12,8)
    move=choices[:,:3]
    direction=obs[:3]/max(np.linalg.norm(obs[:3]),1.e-8)
    drift=np.clip(obs[3:6]-obs[6:9],-1.,1.) if obs[9:12].all() else np.zeros(3)
    first=move*np.minimum(1.,.5/np.maximum(np.linalg.norm(move,axis=1),1.e-8))[:,None]
    first+=.5*drift
    times=np.array([0.,.25,.5,.75,1.,1.25])
    offsets=(np.minimum(times/.5,1.)[None,:,None]*first[:,None,:] +
             np.maximum(times-.5,0.)[None,:,None]*(direction+drift))
    result=[]
    for binary,axes in zip(masks,((0,1),(0,2))):
        # A crop with no visible boundary is censored at the field-of-view radius.
        if binary.all() or not binary.any():
            sd=np.full(binary.shape,1.6 if binary.all() else -1.6)
        else:
            sd=(distance_transform_edt(binary)-distance_transform_edt(1-binary.astype(np.uint8)))*ProjectedLumen.pixel
        radius=(binary.shape[0]-1)//2
        uv=(offsets[:,:,axes]/ProjectedLumen.pixel+radius).clip(0.,2*radius-1.e-6)
        x,y=uv.transpose(2,0,1)
        ix=x.astype(int);iy=y.astype(int)
        dx=x-ix;dy=y-iy
        values=((1-dx)*(1-dy)*sd[iy,ix]+dx*(1-dy)*sd[iy,ix+1]+
                (1-dx)*dy*sd[iy+1,ix]+dx*dy*sd[iy+1,ix+1])
        result.extend([values,values[:,1:]-values[:,:1]])
    return np.concatenate(result,axis=1).clip(-1.6,1.6).astype(np.float32)


def descriptors(h):
    x,b=features(h)
    ray_history=h[:,:,13:21]
    changes=(ray_history[:,-1]-ray_history[:,0]).clamp(-1.6,1.6)
    return torch.cat((x,changes[:,None,:].expand(-1,12,-1)),dim=-1),b


def projected_inputs(h,pixels,base):
    """Use physical clearances and their trends without encoding a vessel's absolute orientation."""
    desc=h[:,-1,OBS_SIZE:].reshape(-1,12,8)
    now=h[:,-1,:OBS_SIZE]
    views=torch.stack((pixels[:,:,:6],pixels[:,:,11:17]),dim=-1)
    narrow,wide=views.amin(-1),views.amax(-1)
    wall=torch.cat((narrow,wide,narrow[:,:,1:]-narrow[:,:,:1],wide[:,:,1:]-wide[:,:,:1]),dim=-1)
    wall_at_prior=wall[torch.arange(len(h)),base,None,:]
    # The two silhouettes can overlap different branches. Keep their disagreement visible.
    gap=h[:,:,13:21].amin(-1)
    axis=nn.functional.normalize(now[:,:3],dim=-1)
    speed=now[:,3:6]
    context=torch.cat((gap,now[:,:3].norm(dim=1,keepdim=True).clamp(max=3.),
                       speed.norm(dim=1,keepdim=True),(speed*axis).sum(1,keepdim=True),
                       (now[:,6:9]*axis).sum(1,keepdim=True),now[:,9:12].amin(1,keepdim=True)),dim=-1)
    return torch.cat((desc[:,:,3:],wall,wall-wall_at_prior,context[:,None].expand(-1,12,-1)),dim=-1)


class WallActionModel(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(width,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.head=nn.Linear(48,3)

    def forward(self,x,base):
        outputs=self.head(self.encoder(x))
        score=outputs[:,:,0]
        return score-score.gather(1,base[:,None]),outputs[:,:,1],outputs[:,:,2]


def fit():
    anchors=read(DEST/'train_windows.jsonl')
    data=np.load(DEST/'training_set.npz')
    h=torch.from_numpy(data['history'])
    x,b=descriptors(h)
    assert b.tolist()==[a['baseline_action'] for a in anchors]
    pixels=torch.from_numpy(np.stack([mask_features(m,s) for m,s in zip(data['wall_masks'],data['history'])]))
    wall=data['local_wall_s']>0
    score=(3*data['safe'].astype(float)+1.5*data['arrived']-1.5*wall-
           .45*np.minimum(data['wall_s'],4.)-1.2*np.minimum(data['particle_events'],2)+.15*data['progress'])
    scores=torch.from_numpy(score).float()
    scores-=scores.gather(1,b[:,None])
    contact=torch.from_numpy(wall).float()
    gap=torch.from_numpy(data['local_min_gap'].clip(0,1.)).float()
    approach=read(DEST/'approaches.jsonl')
    observed=np.load(DEST/'approaches.npz')
    oh=torch.from_numpy(observed['history'])
    ox,ob=descriptors(oh)
    assert ob.tolist()==[r['action'] for r in approach]
    opixels=torch.from_numpy(observed['mask_descriptors'])
    oy=torch.tensor([r['wall_next_2s'] for r in approach],dtype=torch.float32)
    metrics=[]
    for version in SETS:
        xx=x if version=='expanded_rays' else projected_inputs(h,pixels,b)
        approach_x=ox if version=='expanded_rays' else projected_inputs(oh,opixels,ob)
        taken=approach_x[torch.arange(len(ob)),ob]
        source_mask=np.array([version!='small_masks' or a['source']=='former_train' for a in approach])
        positives=np.flatnonzero(source_mask & oy.numpy().astype(bool))
        negatives=np.flatnonzero(source_mask & ~oy.numpy().astype(bool))
        idx=np.array([i for i,a in enumerate(anchors) if version!='small_masks' or a['source']=='former_train'])
        # Equal expected mass for each route inside each event type; repeated flows are correlated.
        buckets={}
        for i in idx:
            a=anchors[i]
            buckets.setdefault(a['kind'],{}).setdefault((a['task'],a['team']),[]).append(i)
        prob=np.zeros(len(anchors))
        for kind,routes in buckets.items():
            mass={'wall':.48,'clean':.31,'particle_near':.11,'particle_contact':.06,'backslip':.04}[kind]
            for group in routes.values():
                prob[group]=mass/(len(routes)*len(group))
        prob/=prob.sum()
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            net=WallActionModel(xx.shape[-1])
            opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
            before=nn.utils.parameters_to_vector(net.parameters()).detach().clone()
            for _ in range(1200):
                ix=rng.choice(len(anchors),40,p=prob)
                value,logit,distance=net(xx[ix],b[ix])
                loss=(nn.functional.smooth_l1_loss(value,scores[ix])+
                      nn.functional.binary_cross_entropy_with_logits(logit,contact[ix])+
                      2.*nn.functional.smooth_l1_loss(distance,gap[ix],beta=.1))
                aj=np.r_[rng.choice(positives,12),rng.choice(negatives,52)]
                baseline_logits=net.head(net.encoder(taken[aj]))[:,1]
                loss+=.8*nn.functional.binary_cross_entropy_with_logits(baseline_logits,oy[aj])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
            with torch.no_grad():
                q,_,_=net(xx[idx],b[idx])
                changed=float((nn.utils.parameters_to_vector(net.parameters())-before).norm())
                mae=float((q-scores[idx]).abs().mean())
            torch.save(dict(width=xx.shape[-1],state=net.state_dict()),DEST/f'{version}_{seed}.pt')
            metrics.append(dict(version=version,seed=seed,windows=len(idx),approaches=int(source_mask.sum()),updates=1200,weight_delta=changed,fit_mae=mae))
    write(DEST/'fit.jsonl',metrics)


@lru_cache(maxsize=3)
def ensemble(version):
    nets=[]
    for seed in SEEDS:
        ck=torch.load(DEST/f'{version}_{seed}.pt',weights_only=True)
        net=WallActionModel(ck['width'])
        net.load_state_dict(ck['state'])
        nets.append(net.eval())
    return nets


@lru_cache(maxsize=1)
def previous_config():
    return json.loads((ORIGINAL/'locked.json').read_text())


class WallPolicy:
    def __init__(self,version,margin):
        self.version=version
        self.margin=margin
        config=previous_config()
        self.previous=Policy(config['mode'],config['margin'])
        self.control_step=0
        self.last_change=-HORIZON
        self.wall_changes=0
        self.masks=None
        self.first_decision=None

    def observe(self,tile,pos):
        if self.version.endswith('_masks'):
            self.masks=tile.local_masks(pos)

    def decision(self,values,reason):
        if self.first_decision is None:
            self.first_decision={'action':values.argmax().item(),'reason':reason}
        return values

    def __call__(self,h,mask):
        self.previous.control_step=self.control_step
        count=self.previous.overrides
        old=self.previous(h,mask)
        if self.version=='previous' or self.previous.overrides!=count:
            return self.decision(old,'previous')
        if self.control_step-max(self.last_change,self.previous.last_override)<HORIZON:
            return self.decision(old,'spacing')
        if not h[0,-1,9:12].all():
            return self.decision(old,'visibility')
        x,base=descriptors(h)
        if self.version.endswith('_masks'):
            image=torch.from_numpy(mask_features(self.masks,h[0].numpy()))
            x=projected_inputs(h,image[None],base)
        predictions=[n(x,base) for n in ensemble(self.version)]
        score,risk,dist=(torch.stack(t) for t in zip(*predictions))
        risk=risk.sigmoid()
        b=base.item()
        if risk[:,0,b].mean()<.30:
            return self.decision(old,'low_predicted_risk')
        # A competing action must improve predicted safety as well as long-horizon outcome.
        relief=risk[:,:,b,None]-risk
        allowed=relief.mean(0)-.5*relief.std(0,unbiased=False)>.08
        value=(score.mean(0)-score.std(0,unbiased=False)).masked_fill(~allowed,-1.e8)
        if value.max().item()<self.margin:
            return self.decision(old,'insufficient_benefit' if allowed.any() else 'no_lower_risk')
        self.last_change=self.control_step
        self.wall_changes+=1
        return self.decision(value,'wall_intervention')


if __name__=='__main__':
    torch.set_num_threads(1)
    fit()
