"""Local common-actuator arbitration and finite-horizon visual predictive controller."""
import numpy as np
from marl.v3.local_camera import RAYS, VIEW_AXES, FEATURE_COUNT, rule_choice, SLOTS

OBS_SIZE = FEATURE_COUNT + 7  # neighbour valid, relative position, relative velocity


def combined_command(requests, navigating, mode):
    ids = np.flatnonzero(navigating)
    if not len(ids):
        return np.zeros(3)
    if len(ids)==1:
        return requests[ids[0]].copy()
    a,b=requests[ids]
    if mode=='average' or a@b >= .5*np.linalg.norm(a)*np.linalg.norm(b):
        return .5*(a+b)
    return a.copy()  # conflicting directions: first assigned cluster has priority


def visual_choice(obs, moves):
    # Same candidate interface as the pilot, with predicted neighbour clearance.
    if not obs[FEATURE_COUNT]:
        return rule_choice(obs[:FEATURE_COUNT],moves)
    scores = local_cost(obs, moves, .5, obs[FEATURE_COUNT+1:FEATURE_COUNT+4],
                        obs[FEATURE_COUNT+4:]+obs[3:6])
    return int(scores.argmin())


def local_cost(obs, pos, t, peer_offset=None, peer_velocity=None):
    cost=np.linalg.norm(obs[:3]-pos,axis=-1)
    for k,axes in enumerate(VIEW_AXES):
        proj=pos[...,axes] @ RAYS.T
        over=(proj+.10-obs[13+4*k:17+4*k]).clip(min=0).max(axis=-1)
        cost=cost+3.*over
    for item in obs[21:FEATURE_COUNT].reshape(SLOTS,7):
        if item[0]:
            gap=np.linalg.norm(pos-item[1:4]-t*(item[4:7]+obs[3:6]),axis=-1)
            cost=cost+5.*np.maximum(.32-gap,0.)
    if peer_offset is not None:
        gap=np.linalg.norm(pos-peer_offset-t*peer_velocity,axis=-1)
        cost=cost+2.*np.maximum(2.-gap,0.)
    return cost


class VisualMPC:
    """Enumerate two reference selections, integrate bounded servos, replan after the first."""
    def __init__(self, speed):
        self.speed=speed
        self.drift=np.zeros(3)
        self.last_stamp=None

    def choose(self,obs,moves,stamp):
        if self.last_stamp!=stamp and obs[9:12].all():
            residual=obs[3:6]-self.speed*obs[6:9]
            self.drift=.8*self.drift+.2*residual.clip(-self.speed,self.speed)
            self.last_stamp=stamp
        count=len(moves)
        first=np.repeat(moves,count,axis=0)
        second=np.tile(moves,(count,1))
        pos=np.zeros_like(first)
        vel=np.broadcast_to(obs[3:6],pos.shape)
        cost=np.zeros(len(pos))
        peer=obs[FEATURE_COUNT+1:FEATURE_COUNT+4] if obs[FEATURE_COUNT] else None
        peer_v=obs[FEATURE_COUNT+4:]+obs[3:6] if peer is not None else None
        for step in range(10):
            if step==5:
                goal=pos+second
            elif step==0:
                goal=first
            u=4.*(goal-pos)-.15*vel
            u/=np.maximum(1.,np.linalg.norm(u,axis=1,keepdims=True))
            vel=.35*vel+.65*(self.speed*u+self.drift)
            pos=pos+.1*vel
            cost+=local_cost(obs,pos,.1*(step+1),peer,peer_v)
        return int(cost.reshape(count,count).min(axis=1).argmin())
