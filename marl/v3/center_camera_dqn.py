"""Direct waypoint DQNs with optional stereo image and local drift features."""
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn

from collections import deque

from marl.v3.direct_waypoint_q import DirectWaypointInputs, DirectWaypointQ
from marl.v3.local_flow_observation import LocalFlow
from marl.v3.local_camera import FEATURE_COUNT, rule_scores

ARMS = ('center_base', 'center_cnn', 'center_flow', 'center_both', 'live_base', 'live_flow', 'live_image',
        'prior_flow', 'prior_flow30', 'prior_flow2', 'prior_safe2', 'prior_safe5')
CNN = ('center_cnn','center_both')
FLOW = ('center_flow','center_both','live_flow','live_image','prior_flow','prior_flow30','prior_flow2','prior_safe2','prior_safe5')
# Liveness arms: deadline fraction, consecutive holds and camera-measured stage
# progress are observed, and stalling is priced during training.
LIVE = ('live_base','live_flow','live_image','prior_flow','prior_flow30','prior_flow2','prior_safe2','prior_safe5')
# Image-derived lumen-following moves replace the eight ring candidates.
IMAGE = ('live_image',)
# Residual Q on the guidance rule: Q = residual + kappa*(rule score - best rule score).
# The residual head starts at zero, so the untrained greedy policy is the rule itself.
PRIOR = {'prior_flow': 10., 'prior_flow30': 30., 'prior_flow2': 2., 'prior_safe2': 2., 'prior_safe5': 5.}
# Safe arms price first contact well above the accumulated time cost of a typical route.
SAFE = ('prior_safe2','prior_safe5')
SAFE_COLLISION_RETURN = -30.
PRIOR_FLOOR = -2.
LIVE_WIDTH = 4
SIDE = 27
PIXEL = .12
GRID = (np.arange(SIDE)-SIDE//2)*PIXEL
XY = np.stack(np.meshgrid(GRID,GRID),axis=-1)
BASE = DirectWaypointInputs.width
FLOW_WIDTH = 4+12*3
# Double-angle projected tangent, transverse offset, left/right clearance and reliability.
LABELS = 6


def geometry(mask):
    weight = mask * np.exp(-np.square(XY).sum(axis=-1)/1.1)
    total = weight.sum()
    centre = (weight[:,:,None]*XY).sum(axis=(0,1))/max(total,1.e-6)
    centred = (XY-centre).reshape(-1,2)
    vals, axes = np.linalg.eigh(centred.T @ (centred*weight.reshape(-1,1))/max(total,1.e-6))
    tangent = axes[:,1]
    if tangent[0] < 0: tangent = -tangent
    normal = np.array([-tangent[1], tangent[0]])
    pixels = np.rint(SIDE//2+np.arange(14)[:,None]*normal).astype(int)
    gaps=[]
    for points in (pixels,SIDE-1-pixels):
        stop=np.flatnonzero(~mask[points[:,1],points[:,0]])
        gaps.append(PIXEL*(stop[0] if len(stop) else 13))
    quality=(vals[1]-vals[0])/max(vals[1],1.e-6)*float(mask[13,13])
    offset=(gaps[1]-gaps[0])/2
    labels=np.array([tangent[0]**2-tangent[1]**2,2*tangent[0]*tangent[1],offset,*gaps,quality])
    return labels,normal


class CameraInputs:
    def __init__(self, arm):
        self.cnn=arm in CNN
        self.flow=arm in FLOW
        self.basic=DirectWaypointInputs()
        self.drift=LocalFlow('drift')
        self.tracer=LocalFlow('tracer')
        self.anchor=None
        self.live=arm in LIVE
        self.deadline=None
        self.hold_run=0
        self.recent=deque()
        self.goal=None
        self.route_remaining=None
        self.prior=arm in PRIOR

    def begin(self, deadline):
        self.deadline=deadline

    def liveness(self, obs, pos, now, anchor):
        # anchor is set only while the previous decision held in this stage.
        self.hold_run=self.hold_run+1 if anchor is not None else 0
        goal=pos+obs[:3]
        # Under pursuit guidance the carrot moves every decision; progress is the remaining route length.
        route=getattr(self,'route_remaining',None)
        if route is None and (self.goal is None or np.linalg.norm(goal-self.goal)>.01):
            self.recent.clear()
        self.goal=goal
        dist=float(np.linalg.norm(obs[:3])) if route is None else float(route)
        self.recent.append((now,dist))
        while len(self.recent)>1 and now-self.recent[1][0]>=2.:
            self.recent.popleft()
        elapsed=now-self.recent[0][0]
        valid=elapsed>=1.
        rate=(self.recent[0][1]-dist)/elapsed/1.5 if valid else 0.
        return np.array([now/self.deadline,min(self.hold_run,8)/4.,np.clip(rate,-1.,2.),float(valid)])

    def observe(self, obs, moves, view, est, i, stamp, sent, speed, dt, anchor, duration):
        pos=est.pos[i]
        masks=view.local_masks(pos)
        base=self.basic(obs,moves,masks,pos,est.frame_time_s)
        data=[base]
        live=self.liveness(obs,pos,est.frame_time_s,anchor) if self.live else None
        if not (self.flow or self.cnn):
            return base if live is None else np.concatenate((base,live)).astype(np.float16)
        assert not (self.prior and self.cnn)
        pooled=masks.reshape(2,SIDE,3,SIDE,3).mean(axis=(2,4))
        binary=pooled>=.5
        shape=[geometry(m) for m in binary]
        if self.flow:
            drift,dq=self.drift.camera(est,i,stamp,sent,speed,dt)
            tracer,tq=self.tracer.camera(est,i,stamp,sent,speed,dt)
            vector, quality = (tracer,tq) if tq>0 else (drift,.45*dq)
            # Predict a bounded P-D servo over its five control ticks. For a
            # repeated hold the target remains at the original measured anchor.
            targets=moves.copy()
            if anchor is not None: targets[-1]=anchor-pos
            endpoint=np.zeros_like(targets)
            length=np.linalg.norm(obs[:3])
            goal=obs[:3]/max(length,1.e-6)
            velocity=np.broadcast_to(est.vel[i],targets.shape).copy()
            gaps=np.full(12,np.inf)
            maps=[distance_transform_edt(np.pad(m,1))[1:-1,1:-1]*PIXEL for m in binary]
            for _ in range(duration):
                cmd=4*(targets-endpoint)-.15*velocity
                cmd/=np.maximum(1,np.linalg.norm(cmd,axis=1,keepdims=True))
                velocity=speed*cmd+vector
                endpoint+=dt*velocity
                for (x,y),clearance in zip(((0,1),(0,2)),maps):
                    ix,iy=np.rint(endpoint[:,[x,y]]/PIXEL+SIDE//2).astype(int).T
                    inside=(ix>=0)&(iy>=0)&(ix<SIDE)&(iy<SIDE)
                    gaps=np.minimum(gaps,np.where(inside,clearance[iy.clip(0,SIDE-1),ix.clip(0,SIDE-1)],0.))
            lateral=np.zeros(12)
            for axes,(label,normal) in zip(((0,1),(0,2)),shape):
                lateral=np.maximum(lateral,label[-1]*np.abs(label[2]+endpoint[:,axes]@normal))
            data.extend((vector,[quality],np.column_stack((endpoint@goal,lateral,gaps)).ravel()))
        if live is not None:
            data.append(live)
        if self.prior:
            scores=rule_scores(obs[:FEATURE_COUNT],moves)
            data.append(np.maximum(scores-scores.max(),PRIOR_FLOOR))
        if self.cnn:
            channels=[]
            for axes,(image,origin),mask in zip(((0,1),(0,2)),view.frames,pooled):
                pixels=np.rint(((pos[list(axes)]-origin)[:,None]+GRID)/view.pixel).astype(int)
                ix,iy=pixels
                valid=(ix>=0)&(ix<image.shape[0]); valid_y=(iy>=0)&(iy<image.shape[1])
                patch=image[np.ix_(ix.clip(0,image.shape[0]-1),iy.clip(0,image.shape[1]-1))].T
                patch=np.where(valid[None,:]&valid_y[:,None],np.clip((patch-view.threshold)*4,-1,2),-1.)
                channels.extend((patch,mask))
            data.extend((np.stack(channels).ravel(),np.stack([pair[0] for pair in shape]).ravel()))
        return np.concatenate(data).astype(np.float16)


class CameraQ(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.cnn=arm in CNN
        self.scalar=BASE+(FLOW_WIDTH if arm in FLOW else 0)+(LIVE_WIDTH if arm in LIVE else 0)
        self.kappa=PRIOR.get(arm)
        self.base=DirectWaypointQ()
        if self.kappa is not None:
            with torch.no_grad():
                self.base.q[-1].weight.zero_();self.base.q[-1].bias.zero_()
        if self.cnn:
            self.encoder=nn.Sequential(nn.Conv2d(2,8,5,stride=3,padding=1),nn.SiLU(),
                nn.Conv2d(8,12,3,stride=2),nn.SiLU(),nn.Flatten(),nn.Linear(12*4*4,24),nn.SiLU())
            self.geometry=nn.Linear(24,LABELS)
        added=self.scalar-BASE+(48 if self.cnn else 0)
        if added:
            old=self.base.frame[0]
            layer=nn.Linear(BASE+added,96)
            with torch.no_grad():
                layer.weight[:,:BASE].copy_(old.weight);layer.bias.copy_(old.bias)
                layer.weight[:,BASE:].zero_()
            self.base.frame[0]=layer

    def values(self,history,mask):
        scalar=history[:,:,:self.scalar].float()
        loss=None
        if self.cnn:
            n,t=history.shape[:2]
            images=history[:,:,self.scalar:-2*LABELS].reshape(-1,2,SIDE,SIDE).float()
            embedding=self.encoder(images)
            label=history[:,:,-2*LABELS:].reshape(-1,LABELS).float()
            loss=nn.functional.smooth_l1_loss(self.geometry(embedding),label)
            scalar=torch.cat((scalar,embedding.reshape(n,t,48)),dim=-1)
        q=self.base(scalar,mask)
        if self.kappa is not None:
            q=q+self.kappa*history[:,-1,self.scalar:self.scalar+12].float()
        return q,loss

    def forward(self,history,mask):
        return self.values(history,mask)[0]


def update_camera(net,target,optimizer,replay,rng,steps):
    """Original prioritized Double-DQN update, with optional image geometry loss."""
    device=next(net.parameters()).device
    h,mask,actions,rewards,next_h,next_mask,discounts=[
        torch.as_tensor(np.asarray(col),device=device) for col in zip(*replay)]
    rewards=rewards.float()
    discounts=discounts.float()
    priorities=np.abs(rewards.cpu().numpy())*.25+1.
    rows=torch.arange(64,device=device)
    for _ in range(steps):
        ids=rng.choice(len(replay),64,p=priorities/priorities.sum())
        idx=torch.as_tensor(ids,device=device)
        with torch.no_grad():
            successor=next_h[idx]
            allowed=next_mask[idx]
            greedy=net(successor,allowed).argmax(1)
            expected=rewards[idx]+discounts[idx]*target(successor,allowed)[rows,greedy]
        q,aux=net.values(h[idx],mask[idx])
        prediction=q[rows,actions[idx]]
        loss=nn.functional.smooth_l1_loss(prediction,expected)
        if aux is not None:
            loss=loss+.1*aux
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        optimizer.step()
        with torch.no_grad():
            for left,right in zip(target.parameters(),net.parameters()):
                left.lerp_(right,.01)
        priorities[ids]=(.25*rewards[idx].abs()+.75*(expected-prediction).detach().abs()+1.e-5).cpu().numpy()
