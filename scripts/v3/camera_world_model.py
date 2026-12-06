"""Short-horizon model-based option planning with an ensemble and a distributional Q prior."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_world_replay as replay

OUT,WIDTH=replay.OUT,replay.WIDTH
FEATURES=2*WIDTH+4
SEED=31793
BONUS=(0.,12.,-14.,-10.,-14.)
TAUS=(torch.arange(25)+.5)/25


class Network(nn.Module):
    def __init__(self,world):
        super().__init__()
        self.world=world
        self.register_buffer('center',torch.zeros(WIDTH))
        self.register_buffer('scale',torch.ones(WIDTH))
        self.register_buffer('low',torch.full((WIDTH,),-10.))
        self.register_buffer('high',torch.full((WIDTH,),10.))
        self.trunk=nn.Sequential(nn.Linear(FEATURES,128),nn.LayerNorm(128),nn.SiLU(),
                                 nn.Linear(128,96),nn.SiLU())
        self.head=nn.Linear(96,3*(WIDTH+7 if world else 25))

    def forward(self,x):
        current=(x[:,:WIDTH]-self.center)/self.scale
        motion=(x[:,:WIDTH]-x[:,WIDTH:2*WIDTH])/self.scale
        inp=torch.cat((current.clamp(-8,8),motion.clamp(-8,8),x[:,2*WIDTH:]),1)
        return self.head(self.trunk(inp)).reshape(len(x),3,-1)

    def outcomes(self,x,raw):
        next_x=x[:,None,:WIDTH]+self.scale*raw[:,:,:WIDTH]
        event=raw[:,:,WIDTH+2:].softmax(-1)
        return (next_x.maximum(self.low).minimum(self.high),raw[:,:,WIDTH],
                (2*raw[:,:,WIDTH+1]).clamp(.1,2.),event)


def read(device):
    fields={}
    files=sorted(OUT.glob('replay_*.npz'))
    if len(files)!=10:
        raise ValueError('Incomplete world model replay')
    for p in files:
        with np.load(p) as d:
            for k in d:
                fields.setdefault(k,[]).append(d[k])
    data={k:torch.from_numpy(np.concatenate(v)).to(device) for k,v in fields.items()}
    return data


def init_net(world,data,indices):
    net=Network(world).to(indices.device)
    s=data['x'][indices,:WIDTH]
    net.center.copy_(s.mean(0))
    net.scale.copy_(s.std(0).clamp_min(.075))
    net.low.copy_(s.amin(0))
    net.high.copy_(s.amax(0))
    return net


def fit_world(data,train_ids,seed,device):
    torch.manual_seed(seed)
    net=init_net(True,data,train_ids)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001)
    ids=np.unique(data['route'][train_ids].cpu().numpy())
    # Whole-trajectory bootstrap preserves within-route dependence.
    boot=np.random.default_rng(seed).choice(ids,len(ids),replace=True)
    multiplicity=dict(zip(*np.unique(boot,return_counts=True)))
    sampler=torch.tensor([multiplicity.get(i,0) for i in data['route'][train_ids].cpu().tolist()],
                         dtype=torch.float32,device=device)
    order=train_ids[torch.multinomial(sampler,2000*256,replacement=True)].reshape(2000,256)
    row=torch.arange(256,device=device)
    for ix in order:
        x,a,y,event=[data[k][ix] for k in ('x','a','next','event')]
        raw=net(x)[row,a]
        delta=((y[:,:WIDTH]-x[:,:WIDTH])/net.scale).clamp(-10.,10.)
        alive=(event==0).float()
        dyn=F.smooth_l1_loss(raw[:,:WIDTH],delta,reduction='none',beta=.75).mean(1)
        loss=(dyn*alive).sum()/alive.sum().clamp_min(1)
        loss=loss+F.smooth_l1_loss(raw[:,WIDTH],data['dense'][ix],beta=.25)
        loss=loss+.20*F.mse_loss(raw[:,WIDTH+1],data['duration'][ix]/2)
        loss=loss+.9*F.cross_entropy(raw[:,WIDTH+2:],event)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
    return net.eval()


def fit_q(data,train_ids,device):
    torch.manual_seed(SEED)
    net=init_net(False,data,train_ids)
    target=init_net(False,data,train_ids)
    target.load_state_dict(net.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    row=torch.arange(256,device=device)
    taus=TAUS.to(device)
    bonus=torch.tensor(BONUS,device=device)
    for it in range(3500):
        ix=train_ids[torch.randint(len(train_ids),(256,),device=device)]
        event=data['event'][ix]
        with torch.no_grad():
            ns=data['next'][ix]
            best=net(ns).mean(2).argmax(1)
            future=target(ns)[row,best]
            g=(event==0)*replay.sim.DISCOUNT**(data['duration'][ix]/.5)
            ret=(data['dense'][ix]+bonus[event])[:,None]+g[:,None]*future
        pred=net(data['x'][ix])[row,data['a'][ix]]
        err=ret[:,None,:]-pred[:,:,None]
        huber=torch.where(err.abs()<1.,.5*err.square(),err.abs()-.5)
        loss=((taus[None,:,None]-(err.detach()<0).float()).abs()*huber).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if (it+1)%100==0:
            target.load_state_dict(net.state_dict())
    return net.eval()


@torch.inference_mode()
def predictive_audit(nets,data,tr,hold):
    x,a,y,event=[data[k][hold] for k in ('x','a','next','event')]
    rows=torch.arange(len(x),device=x.device)
    pred=[n.outcomes(x,n(x)) for n in nets]
    state,reward,duration,prob=[torch.stack([p[k][rows,a] for p in pred]).mean(0) for k in range(4)]
    active=event==0
    scale=nets[0].scale
    def errors(s,r,p):
        collision=(event==2).cpu().numpy()
        confidence=p[:,2].cpu().numpy()
        order=np.argsort(-confidence,kind='stable')
        # Evaluate precision at each distinct score so tied action priors share a threshold.
        boundaries=np.r_[np.flatnonzero(np.diff(confidence[order])),len(order)-1]
        positives=np.cumsum(collision[order])[boundaries]
        precision=positives/(boundaries+1)
        ap=(precision*np.diff(np.r_[0,positives])).sum()/max(1,positives[-1])
        return dict(state_mae_scaled=float(((s[active]-y[active,:WIDTH]).abs()/scale).mean()),
                    dense_reward_mae=float((r-data['dense'][hold]).abs().mean()),
                    terminal_nll=float(F.nll_loss(p.clamp_min(1.e-7).log(),event)),
                    collision_auprc=float(ap))
    means=torch.stack([data['dense'][tr][data['a'][tr]==j].mean() for j in range(3)])
    prior=torch.stack([(torch.bincount(data['event'][tr][data['a'][tr]==j],minlength=5)+1) for j in range(3)])
    prior=prior/prior.sum(1,keepdim=True)
    return dict(ensemble=errors(state,reward,prob),persistence=errors(x[:,:WIDTH],means[a],prior[a]),
                transitions=len(hold),collisions=int((event==2).sum()),duration_mae_s=float((duration-data['duration'][hold]).abs().mean()))


def fit():
    out=OUT/'models.pt'
    if out.exists():
        return
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    data=read(device)
    ids=np.unique(data['route'].cpu().numpy())
    hold_ids=np.random.default_rng(SEED).choice(ids,len(ids)//8,replace=False)
    mask=torch.isin(data['route'],torch.from_numpy(hold_ids).to(device))
    tr=torch.where(~mask)[0]
    hold=torch.where(mask)[0]
    models=[fit_world(data,tr,SEED+11*j,device) for j in range(3)]
    q=fit_q(data,tr,device)
    diag=predictive_audit(models,data,tr,hold)
    diag.update(train_routes=len(ids)-len(hold_ids),hold_routes=len(hold_ids),hold_indices=hold_ids.tolist(),
                transitions_total=len(mask),action_counts=torch.bincount(data['a']).tolist())
    replay.exp.save(OUT/'prediction_audit.json',diag)
    torch.save(dict(world=[m.cpu().state_dict() for m in models],q=q.cpu().state_dict()),out.with_suffix('.tmp'))
    out.with_suffix('.tmp').replace(out)
    print('fit',len(tr),'held out',diag['ensemble'],diag['persistence'],flush=True)


@lru_cache(maxsize=1)
def load_models():
    payload=torch.load(OUT/'models.pt',weights_only=True,map_location='cpu')
    q=Network(False)
    q.load_state_dict(payload['q'])
    models=[]
    for weights in payload['world']:
        net=Network(True)
        net.load_state_dict(weights)
        models.append(net.eval())
    return q.eval(),models


def q_values(q,x):
    return q(x).sort(2).values[:,:,:8].mean(2)


def model_values(net,q,x,depth):
    """Expand each possible first action, keep the best second action, discount at its predicted duration."""
    state,dense,duration,prob=net.outcomes(x,net(x))
    b=len(x)
    current=x[:,:WIDTH,None].transpose(1,2).expand(b,3,WIDTH)
    action=torch.eye(4,device=x.device)[:3].expand(b,3,4)
    next_x=torch.cat((state,current,action),2).reshape(-1,FEATURES)
    continuation=(q_values(q,next_x) if depth==1 else model_values(net,q,next_x,depth-1)).amax(1).reshape(b,3)
    return dense+prob@x.new_tensor(BONUS)+prob[:,:,0]*replay.sim.DISCOUNT**(duration/.5)*continuation


@torch.inference_mode()
def select_action(x,arm,config):
    q,models=load_models()
    x=torch.from_numpy(x[None])
    value=q_values(q,x)[0]
    if arm=='world':
        depth,blend=config
        predictions=torch.stack([model_values(net,q,x,depth)[0] for net in models])
        relative=predictions-predictions[:,:1]
        value=(1.-blend)*(value-value[0])+blend*(relative.mean(0)-.7*relative.std(0))
    elif arm!='q_only':
        raise ValueError(arm)
    best=int(value.argmax())
    return best if value[best]-value[0]>.10 else 0
