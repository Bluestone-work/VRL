"""Fit visual actions with paired short-model returns and clipped PPO before full-episode PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import run_camera_rl_six as prev

sim, cam, exp = prev.sim, prev.sim.cam, prev.exp
OUT = sim.OUT / 'visual_surrogate_ppo'
SEED = 64073
EPOCHS = (12, 24, 40)
STD = .18


def read_data(device):
    arrays = {}
    for file in sorted(sim.previous.hist.OUT.glob('states_*.npz')):
        rows = exp.load(file.with_suffix('.json'))
        with np.load(file) as d:
            boundaries = np.cumsum([(r['decisions']+1)//2 for r in rows])
            if not len(boundaries) or boundaries[-1] != len(d['image']):
                raise ValueError('Training episode boundaries mismatch')
            fields = {k:d[k] for k in ('image','state','dyn','segments','obstacles')}
            fields['image'] = fields['image'][:,:2]
            fields['state'] = fields['state'][:,:cam.WIDTH]
            for k,x in fields.items():
                arrays.setdefault(k, []).append(x)
    data = {k:torch.from_numpy(np.concatenate(chunks)).to(device) for k,chunks in arrays.items()}
    return data


def clipped_reference(state, residual):
    base = state[:,14:17]
    ref = base + residual
    maxnorm = base.norm(dim=1, keepdim=True).clamp_min(.78)
    return ref * (maxnorm / ref.norm(dim=1, keepdim=True).clamp_min(1.e-7)).clamp_max(1.)


def step_reward(batch, mu):
    """Reward of one .5-s action in the local plant. True route and flow are training-only."""
    state, seg, dyn, obst = [batch[k] for k in ('state','segments','dyn','obstacles')]
    n = len(state)
    row = torch.arange(n, device=state.device)
    p = torch.zeros_like(mu)
    vel = dyn[:,6:9]
    ref = clipped_reference(state, mu)
    # A .10-s delayed measurement initiates each five-tick servo move.
    target = ref + dyn[:,:3]
    last_pos = dyn[:,:3]
    radius = (seg[:,:,8] + seg[:,:,9]) * .5
    start_v = dyn[:,3:6]
    body = dyn[:,10]
    total = torch.zeros_like(body)
    min_gap = torch.full_like(body, 4.)
    min_sep = torch.full_like(body, 20.)
    for tick in range(5):
        delta = p[:,None] - seg[:,:,:3]
        u = ((delta * seg[:,:,3:6]).sum(2)).clamp_min(0.).minimum(seg[:,:,6])
        radial = (delta - u[:,:,None]*seg[:,:,3:6]).norm(dim=2)
        idx = radial.argmin(1)
        r = radial[row,idx]
        lumen = torch.lerp(seg[row,idx,8], seg[row,idx,9], u[row,idx] / seg[row,idx,6].clamp_min(.001))
        gap = lumen-r
        gain = .20 + .80*(gap/(4*body).clamp_min(.04)).clamp(0.,1.)
        u_servo = 4.*(target-last_pos)-.15*vel
        u_servo = u_servo / u_servo.norm(dim=1,keepdim=True).clamp_min(1.)
        vel = 1.5*dyn[:,9:10]*gain[:,None]*u_servo + start_v
        last_pos = p
        p = p + .1*vel
        delta = p[:,None]-seg[:,:,:3]
        along = (delta*seg[:,:,3:6]).sum(2).clamp_min(0.).minimum(seg[:,:,6])
        radius_dist = (delta-along[:,:,None]*seg[:,:,3:6]).norm(dim=2)
        near = radius_dist.argmin(1)
        new_r = radius_dist[row,near]
        wall = torch.lerp(seg[row,near,8],seg[row,near,9],along[row,near]/seg[row,near,6].clamp_min(.001))-new_r
        sep = (p[:,None]-obst[:,:,:3]-(tick+1)*.1*obst[:,:,3:]).norm(dim=2).amin(1)
        min_gap = torch.minimum(min_gap,wall)
        min_sep = torch.minimum(min_sep,sep)
        total -= .15 * (new_r.square()/radius[row,near].clamp_min(.18))
    ahead = torch.minimum((seg[:,:,7]+seg[:,:,6]).amax(1), torch.full_like(body,.78))
    k = (seg[:,:,7]<=ahead[:,None]).sum(1).sub(1).clamp(0,seg.shape[1]-1)
    waypoint = seg[row,k,:3] + (ahead-seg[row,k,7])[:,None]*seg[row,k,3:6]
    reward = total - 2.4*(p-waypoint).norm(dim=1)
    reward -= 3.2*F.softplus((.16-min_gap)*22)/22 + 6.0*F.softplus((.30-min_sep)*16)/16
    reward -= 1.2*torch.sigmoid(-min_gap*34.) + 2.4*torch.sigmoid((.18-min_sep)*27.)
    return reward


def train():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cam.single_thread()
    torch.manual_seed(SEED)
    data = read_data(device)
    actor = cam.ActorCritic().to(device)
    actor.load_state_dict(torch.load(sim.PARENT,weights_only=True,map_location=device))
    actor_opt = torch.optim.AdamW(actor.parameters(),lr=4.e-5)
    keep = ('state','segments','dyn','obstacles')
    with torch.no_grad():
        parent = torch.cat([actor(data['image'][i],data['state'][i])[0]
                            for i in torch.arange(len(data['state']),device=device).split(768)])
    for epoch in range(1,max(EPOCHS)+1):
        for ids in torch.randperm(len(parent),device=device).split(768):
            image, state = data['image'][ids], data['state'][ids]
            batch = {k:data[k][ids] for k in keep}
            with torch.no_grad():
                mean = actor(image,state)[0]
                eps = torch.randn_like(mean)
                # Common random numbers: the sign pair shares this state and its local plant.
                a = torch.stack((mean+STD*eps,mean-STD*eps),dim=1)
                anchor_reward = step_reward(batch,parent[ids])
                reward = torch.stack([step_reward(batch,a[:,j]) for j in range(2)],dim=1)-anchor_reward[:,None]
                # Exogenous reset at the end of the short branch. Both actions
                # have the identical data-continuation distribution; its baseline cancels.
                advantages = reward - reward.mean(1,keepdim=True)
                old_logp = -.5*((a-mean[:,None])/STD).square().sum(2)
            for _ in range(2):
                mu = actor(image,state)[0]
                logp = -.5*((a-mu[:,None])/STD).square().sum(2)
                ratio = (logp-old_logp).clamp(-6.,6.).exp()
                adv = advantages / advantages.std().clamp_min(.04)
                anchor = (clipped_reference(state,mu)-clipped_reference(state,parent[ids])).square().sum(1).mean()
                loss = -torch.minimum(ratio*adv,ratio.clamp(.86,1.14)*adv).mean()+.85*anchor
                actor_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),.7)
                actor_opt.step()
        if epoch in EPOCHS:
            sim.previous.run.save_weights(actor,OUT/f'local_{epoch}.pt')
            print('model-rollout PPO epoch',epoch,flush=True)


def episode(job):
    index, split, filename = job
    return cam.run_episode((index,split,'actor',str(filename),0))[0]


def evaluate(pool, cases, folder, name, weight):
    folder.mkdir(exist_ok=True)
    file=folder/(name+'.json')
    if not file.exists():
        rows=list(pool.map(episode,[(r['index'],'test',weight) for r in cases],chunksize=1))
        exp.save(file,prev.old.checked(rows,cases))
    return prev.old.checked(exp.load(file),cases)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    val=exp.load(sim.OUT/'cohorts.json')['validation']
    parent=exp.load(sim.OUT/'validation/parent.json')
    sources=sorted(sim.previous.hist.OUT.glob('states_*.npz'))
    cam.fix_json(OUT/'protocol.json',dict(source=cam.digest(__file__), parent=cam.digest(sim.PARENT),
        training='1920 training episodes; full camera actor from model_3. Paired Gaussian actions in a five-step local model, clipped PPO. Follow with a true-episode PPO stage. Report surrogate-only as mandatory ablation.',
        training_chunks={f.name:cam.digest(f) for f in sources}, seed=SEED, checkpoints=EPOCHS,
        selection='Select local checkpoint by paired rescues minus 1.5 losses on 256 validation routes, then train candidate with real episode PPO.',
        validation_sha=cam.digest(sim.OUT/'cohorts.json')))
    if not (OUT/'local_40.pt').exists():
        train()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=cam.single_thread) as pool:
        scores={}
        for epoch in EPOCHS:
            name=f'local_{epoch}'
            rows=evaluate(pool,val,OUT/'validation',name,OUT/(name+'.pt'))
            scores[name]=exp.metrics(parent,rows)
            print('local validation',name,scores[name],flush=True)
        best=max(scores,key=lambda k:exp.ranking(scores[k]))
        cam.fix_json(OUT/'selection.json',dict(checkpoint=best,validation=scores,
                     sha256=cam.digest(OUT/(best+'.pt')),protocol=cam.digest(OUT/'protocol.json')))


if __name__=='__main__':
    main()
