"""Score feasible moves in camera coordinates, with a learned residual for each alternative."""
import numpy as np
import torch
from torch import nn

from marl.v3.local_camera import FEATURE_COUNT, SLOTS

DESCRIPTORS = 8


def describe_moves(obs, moves, speed, duration, radius):
    # Estimate the lumped disturbance from delayed visual velocity and the associated command.
    measured = obs[9:12].all()
    drift = np.clip(obs[3:6] - speed*obs[6:9], -speed, speed) if measured else np.zeros(3)
    length = np.linalg.norm(moves,axis=1)
    nominal = moves * np.minimum(1., duration*speed/np.maximum(length,1.e-8))[:,None]
    displacement = nominal + duration*drift
    goal = obs[:3]
    progress = np.linalg.norm(goal) - np.linalg.norm(goal-displacement,axis=1)
    dx,dy,dz = displacement.T
    ray_projection = np.column_stack((dx,-dx,dy,-dy,dx,-dx,dz,-dz))
    # The silhouette rays are distances to a projected edge from the tracked centre.
    clearance = (obs[13:21] - ray_projection).min(axis=1) - radius
    particle_gap = np.full(len(moves),1.6)
    for slot in obs[21:FEATURE_COUNT].reshape(SLOTS,7):
        if slot[0]:
            relative_motion = displacement - duration*(obs[3:6]+slot[4:])
            frac = np.clip((relative_motion@slot[1:4]) /
                           np.maximum(np.square(relative_motion).sum(axis=1),1.e-8),0.,1.)
            dist = np.linalg.norm(slot[1:4] - frac[:,None]*relative_motion, axis=1)
            particle_gap = np.minimum(particle_gap,dist)
    lateral = np.linalg.norm(displacement - (np.outer(displacement@goal,goal) /
                             max(float(goal@goal),1.e-8)),axis=1)
    return np.column_stack((moves,progress,clearance,particle_gap,lateral,length)).astype(np.float32)


class CandidateQ(nn.Module):
    def __init__(self, width, count, correction_limit=None):
        super().__init__()
        self.width = width
        self.count = count
        self.correction_limit = correction_limit
        self.encoder = nn.LSTM(width,32,batch_first=True)
        self.value = nn.Linear(32,1)
        self.score = nn.Sequential(nn.Linear(32+DESCRIPTORS,48),nn.ReLU(),nn.Linear(48,1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, history, mask):
        context = self.encoder(history[:,:,:self.width])[0][:,-1]
        choices = history[:,-1,self.width:].reshape(-1,self.count,DESCRIPTORS)
        local = torch.cat((context[:,None,:].expand(-1,self.count,-1),choices),dim=-1)
        prior = (choices[:,:,3] - 2.*torch.relu(.16-choices[:,:,4]) -
                 4.*torch.relu(.32-choices[:,:,5]) - .05*choices[:,:,6])
        correction = self.score(local).squeeze(-1)
        if self.correction_limit is not None:
            correction = self.correction_limit * torch.tanh(correction / self.correction_limit)
        advantage = correction + prior
        mean = (advantage*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
        return (self.value(context)+advantage-mean).masked_fill(~mask,-1.e8)
