"""Learn optical navigation with measured motion history and a differentiable two-decision return."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_model_return as old

cam, exp, run = old.cam, old.cam.prev, old.run
OUT = cam.OUT.parent / 'camera_motion_history'
PARENT = cam.OUT / 'model_3.pt'
# Two image planes at each of three decisions. All translations are from the camera.
STAGES = ((4521000, 768), (4525000, 576), (4529000, 576))
WORKERS = 16


class VisionPolicy(cam.ActorCritic):
    def __init__(self, use_history=True):
        super().__init__()
        self.use_history = use_history
        if use_history:
            self.encoder[0] = nn.Conv2d(6,16,5,stride=2,padding=2)
            self.trunk[0] = nn.Linear(384 + cam.WIDTH + 12,128)


def initialize(use_history):
    model = VisionPolicy(use_history)
    src = torch.load(PARENT, weights_only=True, map_location='cpu')
    if use_history:
        wide = model.state_dict()
        for key in ('encoder.0.weight', 'trunk.0.weight'):
            weight = torch.zeros_like(wide[key])
            weight[:, :src[key].shape[1]] = src[key]
            src[key] = weight
    model.load_state_dict(src)
    return model


@lru_cache(maxsize=4)
def load_model(path, use_history):
    model = VisionPolicy(use_history)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


@lru_cache(maxsize=128)
def symmetry(flip_x, flip_y, flip_z, swap):
    signs = np.array([flip_x,flip_y,flip_z],np.float32)
    order = [0,2,1] if swap else [0,1,2]
    return signs, order


def mirror(batch, rng):
    # XY/XZ share x. Reflect the physical coordinate axes and optionally exchange y and z.
    sx, sy, sz = (int(v) for v in rng.choice([-1,1],3))
    swap = bool(rng.integers(2))
    signs, order = symmetry(sx,sy,sz,swap)
    def vector(v, signed=True):
        return (v * v.new_tensor(signs) if signed else v)[...,order]
    def image_transform(x):
        shape=x.shape
        planes=x.reshape(len(x),-1,2,shape[-2],shape[-1])
        if sx<0:
            planes=planes.flip([-1])
        views=[]
        for vi, sign in enumerate((sy,sz)):
            view=planes[:,:,vi]
            views.append(view.flip([-2]) if sign < 0 else view)
        return torch.stack(views[::-1] if swap else views,2).reshape(shape)
    state=batch['state'].clone()
    for i in (0,4,7,14,17):
        state[:,i:i+3]=vector(state[:,i:i+3])
    state[:,10:13]=vector(state[:,10:13],False)
    particles=state[:,20:55].reshape(-1,5,7)
    for i in (1,4):
        particles[:,:,i:i+3]=vector(particles[:,:,i:i+3])
    if state.shape[1] > cam.WIDTH:
        state[:,55:]=vector(state[:,55:].reshape(-1,4,3)).flatten(1)
    seg=batch['segments'].clone()
    seg[:,:,:3]=vector(seg[:,:,:3])
    seg[:,:,3:6]=vector(seg[:,:,3:6])
    dyn=batch['dyn'].clone()
    for i in (0,3,6):
        dyn[:,i:i+3]=vector(dyn[:,i:i+3])
    return dict(batch,image=image_transform(batch['image']),state=state,segments=seg,dyn=dyn,
                obstacles=vector(batch['obstacles'].reshape(-1,3,2,3)).reshape(-1,3,6))


def rollout(job):
    index, split, filename, use_history, score_training = job
    if score_training and split != 'train':
        raise ValueError('Simulator motion labels only available for training')
    row, team, flow = exp.nav.random_route(index,split)
    i=int(team[-1])
    prior=exp.Steering(cam.PRIOR)
    actor=load_model(filename,use_history)
    if score_training:
        import json
        scene,_=exp.nav.scene_graph(json.dumps(row['task'],sort_keys=True))
        ids=np.asarray(row['paths'][i])
        points=scene.geometry[ids]
        differences=np.diff(points,axis=0)
        good=np.linalg.norm(differences,axis=1)>1.e-7
        start=points[:-1][good]
        ab=differences[good]
        length=np.linalg.norm(ab,axis=1)
        direction=ab/length[:,None]
        arc=np.r_[0.,np.cumsum(length[:-1])]
        ends=np.column_stack([ids[:-1][good],ids[1:][good]])
    history=[]
    samples=[]
    pending=None
    count=0

    def transform(obs,moves,masks,pos,goal):
        nonlocal count,pending
        options=prior.transform(obs,moves,masks,pos,goal)
        base=options[cam.visual_choice(obs, options)]
        image,state=cam.observe(obs,masks,base,prior.drift)
        if history:
            last=history[-1]
            older=history[0]
        else:
            last=older=(image,pos,base)
        frames=np.concatenate((image,last[0],older[0]))
        extra=np.r_[pos-last[1],last[1]-older[1],last[2],older[2]].astype(np.float32)
        full=np.r_[state,extra]
        with torch.inference_mode():
            mu,_=actor(torch.from_numpy((frames if use_history else image)[None]),
                       torch.from_numpy((full if use_history else state)[None]))
        ref=cam.limited(base + mu.numpy()[0],max(.78,np.linalg.norm(base)))
        history.append((image,pos.copy(),ref.copy()))
        del history[:-2]
        if score_training and count%2==0:
            pending=(frames,full,pos.copy())
        count+=1
        return np.broadcast_to(ref,moves.shape)

    def record(t,ep,est,requests,command,done):
        nonlocal pending
        if pending is None:
            return
        frames,state,pos=pending
        pending=None
        env=ep.env
        p=env.positions_mm[i]
        along=np.clip(((p-start)*direction).sum(1),0.,length)
        dist=np.linalg.norm(p-start-along[:,None]*direction,axis=1)
        near=dist.argmin()
        seg=np.clip(near+np.arange(-5,6),0,len(start)-1)
        segments=np.c_[start[seg]-p,direction[seg],length[seg],arc[seg]-arc[near]-along[near],
                       env.solution['radius_mm'][ends[seg]]-env.body_radius[i]]
        true_flow=env.transport.velocity_mm_s(p[None],env.edges[i:i+1],env.solution)[0]*ep.var.q(t)
        ids_live=np.flatnonzero(env.active & (np.arange(len(env.active))>=env.num_robots))
        obstacles=np.full((3,6),20.)
        if len(ids_live):
            nearest=ids_live[np.argsort(np.linalg.norm(env.positions_mm[ids_live]-p,axis=1))[:3]]
            obstacles[:len(nearest),:3]=env.positions_mm[nearest]-p
            obstacles[:len(nearest),3:]=env.transport.velocity_mm_s(env.positions_mm[nearest],env.edges[nearest],
                                                                    env.solution)*ep.var.q(t)
        dyn=np.r_[pos-p,true_flow,env.velocity_mm_s[i],ep.var.gain0[i],env.body_radius[i]]
        samples.append((frames,state,segments,dyn,obstacles))

    r,_,_=exp.nav.episode(row,flow,team,'rule',12,None,exp.nav.SEED+index,first_contact_ends=True,
                          image_guidance='forks',active_speed_mm_s=1.5,candidate_transform=transform,
                          on_command=record if score_training else None)
    result=dict(index=index,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
                target=row['targets'][i],flow=flow,ending=r['ending'],time_s=r['time_s'],actual_s=r['elapsed_s'],
                decisions=count)
    arrays=[np.asarray(x,np.uint8 if k==0 else np.float32) for k,x in enumerate(zip(*samples))]
    return result,arrays


def collect(stage, filename, history):
    files=[]
    start,total=STAGES[stage]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=cam.single_thread) as pool:
        for j in range(start,start+total,96):
            path=OUT/f'states_{j}.npz'
            files.append(path)
            if path.exists():
                continue
            jobs=[(k,'train',str(filename),history,True) for k in range(j,j+96)]
            results=list(pool.map(rollout,jobs,chunksize=2))
            vectors={}
            for key,arrays in zip(('image','state','segments','dyn','obstacles'),zip(*(a for _,a in results))):
                vectors[key]=np.concatenate(arrays)
            temp=path.with_suffix('.npz.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream,**vectors)
            exp.save(path.with_suffix('.json'),[r for r,_ in results])
            temp.replace(path)
    return files


def trajectory_cost(actor, batch):
    state,seg,dyn = batch['state'],batch['segments'],batch['dyn']
    # The second command is an inertia/continuation forecast of the same reference
    # direction. The deployed controller still observes the camera and replans every five ticks.
    action,_=actor(batch['image'],state)
    base=state[:,14:17]
    cap=base.norm(dim=1,keepdim=True).clamp_min(.78)
    ref=base+action
    ref=ref*(cap/ref.norm(dim=1,keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
    p=torch.zeros_like(ref)
    v=dyn[:,6:9]
    target=ref+dyn[:,:3]
    cost=0.
    for tick in range(1,11):
        if tick==6:
            target=p+ref
        force=4.*(target-p)-.15*v
        force=force/force.norm(dim=1,keepdim=True).clamp_min(1.)
        v=.18*v+.82*(1.5*dyn[:,9:10]*force+dyn[:,3:6])
        p=p+.1*v
        if tick not in (2,5,9):
            continue
        delta=p[:,None]-seg[:,:,:3]
        along=(delta*seg[:,:,3:6]).sum(2).clamp_min(0.).minimum(seg[:,:,6])
        radial=(delta-along[:,:,None]*seg[:,:,3:6]).norm(dim=2)
        j=radial.argmin(1)
        b=torch.arange(len(j),device=j.device)
        arc=along[b,j]+seg[b,j,7]
        r=radial[b,j]
        rad=torch.lerp(seg[b,j,8],seg[b,j,9],along[b,j]/seg[b,j,6]).clamp_min(.10)
        gap=rad-r
        obstacles=batch['obstacles']
        sep=(p[:,None]-obstacles[:,:,:3]-.1*tick*obstacles[:,:,3:]).norm(dim=2).amin(1)
        risk=(1.6*r.square()/rad.clamp_min(.25)+12.*(.22-gap).relu().square()
              +9.*(.39-sep).relu().square())
        cost=cost+{2:.35,5:1.,9:.42}[tick]*(risk-arc)
    return cost.mean()+.05*action.square().sum(1).mean()


def fit(branch, files, source, stage, device):
    dest=OUT/f'{branch}_{stage+1}.pt'
    if dest.exists():
        return dest
    use_history=branch=='history'
    model=initialize(use_history).to(device)
    if stage:
        model.load_state_dict(torch.load(source,weights_only=True,map_location=device))
    pieces={}
    for p in files:
        with np.load(p) as data:
            for key,values in data.items():
                if not use_history:
                    if key=='image':
                        values=values[:,:2]
                    elif key=='state':
                        values=values[:,:cam.WIDTH]
                pieces.setdefault(key,[]).append(values)
    data=run.tensors({k:np.concatenate(v) for k,v in pieces.items()},device)
    rng=np.random.default_rng(5891+stage)
    torch.manual_seed(5891+stage)
    opt=torch.optim.AdamW(model.parameters(),lr=(.00032 if stage==0 else .00020))
    for epoch in range(12 if stage==0 else 9):
        for idx in torch.randperm(len(data['state']),device=device).split(320):
            minibatch=mirror({k:v[idx] for k,v in data.items()},rng)
            opt.zero_grad()
            loss=trajectory_cost(model,minibatch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    run.save_weights(model,dest)
    return dest


def main():
    cam.single_thread()
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(exist_ok=True)
    protocol=dict(method='CNN trained through a differentiable short-horizon dynamics model; initialise from model_3.',
                  input='Same noisy optical signal and sparse landmarks; current and two prior decision frames plus observed translations and previous local references.',
                  training='Random coordinate reflections and exchange of stereo y/z axes, trajectories from current history actor, 0.2/0.5/0.9-second costs, 0.1-second internal ticks.',
                  branches=['single','history'],collections=STAGES,seed=5891,workers=WORKERS,
                  parent_sha256=cam.digest(PARENT),source_sha256=cam.digest(__file__),
                  selection='Compare three history checkpoints against model_3 on validation. Maximise rescues minus 1.5 losses; ties prefer fewer losses, then shorter scored time. Compare matched single-frame checkpoint as an ablation.',
                  evaluation='One primary exact two-sided McNemar test on 768 new routes, plus same-stage single-frame ablation. Frozen weights. No physical-truth inputs during evaluation.')
    cam.fix_json(OUT/'protocol.json',protocol)
    files=[]
    ckpt={'history':PARENT,'single':PARENT}
    for stage in range(3):
        files.extend(collect(stage,ckpt['history'],stage>0))
        for branch in ('history','single'):
            ckpt[branch]=fit(branch,files,ckpt[branch],stage,device)
        print('completed stage',stage+1,flush=True)


if __name__=='__main__':
    main()
