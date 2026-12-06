"""Optimise an optical actor by differentiating a short-horizon simulation reward."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_residual as run

cam = run.cam
OUT = run.OUT
STEPS = (0.25, 0.5)
TRAIN = ( (3240000, 768), (3250000, 384), (3260000, 384) )


def geometry_episode(job):
    index, filename = job
    row, team, flow = cam.prev.nav.random_route(index, 'train')
    i = int(team[-1])
    scene, _ = cam.prev.nav.scene_graph(json.dumps(row['task'], sort_keys=True))
    ids = np.array(row['paths'][i])
    points = scene.geometry[ids]
    real = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1.e-7
    aa = points[:-1][real]
    ab = np.diff(points, axis=0)[real]
    lengths = np.linalg.norm(ab, axis=1)
    unit = ab / lengths[:, None]
    arcs = np.r_[0., np.cumsum(lengths[:-1])]
    ends = np.column_stack([ids[:-1][real], ids[1:][real]])
    actor = cam.network(filename) if filename else None
    prior = cam.prev.Steering(cam.PRIOR)
    samples = []
    step = None
    every = 2
    n = 0

    def transform(obs, moves, masks, pos, goal):
        nonlocal step, n
        options = prior.transform(obs, moves, masks, pos, goal)
        base = options[cam.visual_choice(obs, options)]
        image, state = cam.observe(obs, masks, base, prior.drift)
        step = (image, state, pos.copy(), base, obs[3:6].copy()) if n % every == 0 else None
        n += 1
        if actor is None:
            return options
        with torch.inference_mode():
            mean, _ = actor(torch.from_numpy(image[None]), torch.from_numpy(state[None]))
        ref = cam.limited(base + mean.numpy()[0], max(.78, np.linalg.norm(base)))
        return np.broadcast_to(ref, moves.shape)

    def record(t, ep, est, requests, command, done):
        nonlocal step
        if step is None:
            return
        image, state, pos, base, velocity = step
        step = None
        env = ep.env
        p = env.positions_mm[i]
        along = np.clip(((p - aa) * unit).sum(1), 0., lengths)
        distance = np.linalg.norm(p - aa - along[:, None] * unit, axis=1)
        nearest = distance.argmin()
        seg = np.clip(nearest + np.arange(-5, 6), 0, len(aa) - 1)
        # Scoring side only. Endpoints are expressed relative to the current physical position.
        segments = np.c_[aa[seg] - p, unit[seg], lengths[seg], arcs[seg] - arcs[nearest] - along[nearest],
                         env.solution['radius_mm'][ends[seg]] - env.body_radius[i]]
        true_flow = env.transport.velocity_mm_s(p[None], env.edges[i:i+1], env.solution)[0] * ep.var.q(t)
        part = np.flatnonzero(env.active & (np.arange(len(env.active)) >= env.num_robots))
        offsets = np.full((3, 6), 20.)
        if len(part):
            close = part[np.argsort(np.linalg.norm(env.positions_mm[part] - p, axis=1))[:3]]
            offsets[:len(close), :3] = env.positions_mm[close] - p
            offsets[:len(close), 3:] = env.transport.velocity_mm_s(env.positions_mm[close], env.edges[close],
                                                                  env.solution) * ep.var.q(t)
        dyn = np.r_[pos - p, true_flow, env.velocity_mm_s[i], ep.var.gain0[i], env.body_radius[i]]
        samples.append((image, state, segments, dyn, offsets))

    r, _, _ = cam.prev.nav.episode(row, flow, team, 'rule', 12, None, cam.prev.nav.SEED + index,
                                  first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.5,
                                  candidate_transform=transform, on_command=record)
    return (dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                 start=row['starts'][i], target=row['targets'][i], ending=r['ending']),
            [np.asarray(x, np.uint8 if k == 0 else np.float32) for k,x in enumerate(zip(*samples))])


def collect(iteration, filename):
    start, total = TRAIN[iteration]
    keys = ('image', 'state', 'segments', 'dynamics', 'particles')
    files = []
    with ProcessPoolExecutor(max_workers=14, initializer=cam.single_thread) as pool:
        for j in range(start, start+total, 96):
            dest = OUT / f'model_data_{j}.npz'
            files.append(dest)
            if dest.exists():
                continue
            runs = list(pool.map(geometry_episode, [(k, filename) for k in range(j, j+96)], chunksize=2))
            data = {k: np.concatenate([arrays[t] for _, arrays in runs]) for t, k in enumerate(keys)}
            cam.prev.save(dest.with_suffix('.json'), [r for r,_ in runs])
            temp = dest.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f, **data)
            temp.replace(dest)
    return files


def objective(actor, batch):
    image, state, seg, dyn, obstacles = [batch[k] for k in ('image','state','segments','dynamics','particles')]
    residual, _ = actor(image, state)
    base = state[:, 14:17]
    # The actor outputs exactly the same bounded local reference during training and execution.
    cap = base.norm(dim=1, keepdim=True).clamp_min(.78)
    ref = base + residual
    ref = ref * (cap / ref.norm(dim=1, keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
    desired = ref + dyn[:, :3]
    predicted = torch.zeros_like(desired)
    velocity = dyn[:, 6:9]
    cost = torch.zeros(len(ref), device=ref.device)
    # Smooth approximate servo and transport, used only to differentiate training reward.
    for tick in range(1, 6):
        force = 4. * (desired - predicted) - .15 * velocity
        force = force / force.norm(dim=1, keepdim=True).clamp_min(1.)
        velocity = .18 * velocity + .82 * (1.5 * dyn[:, 9:10] * force + dyn[:, 3:6])
        predicted = predicted + .1 * velocity
        if tick not in (2, 5):
            continue
        delta = predicted[:, None] - seg[:, :, :3]
        along = ((delta * seg[:, :, 3:6]).sum(2).clamp_min(0.)).minimum(seg[:, :, 6])
        radial = (delta - along[:, :, None] * seg[:, :, 3:6]).norm(dim=2)
        idx = radial.argmin(1)
        b = torch.arange(len(idx), device=idx.device)
        arc = along[b,idx] + seg[b,idx,7]
        r = radial[b,idx]
        alpha = along[b,idx] / seg[b,idx,6]
        lumen = torch.lerp(seg[b,idx,8], seg[b,idx,9], alpha).clamp_min(.10)
        gap = lumen - r
        obstacle_gap = (predicted[:, None] - obstacles[:, :, :3] - .1*tick*obstacles[:, :, 3:]).norm(dim=2).amin(1)
        penalty = (1.35*r.square() / lumen.clamp_min(.25) + 8.*(.20-gap).relu().square()
                   + 7.*(.37-obstacle_gap).relu().square())
        cost = cost + (1. if tick == 5 else .35) * (penalty - arc)
    return cost.mean() + .04 * residual.square().sum(1).mean()


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(run.SEED)
    cam.single_thread()
    protocol = dict(method='Model-based short-horizon policy optimization from zero residual with a training-only differentiated surrogate of magnetic tracking, flow and tube reward.',
                    collections=list(TRAIN), training_only='True local route segments, radius, particles, drift and actuator gain evaluate the reward of candidate commands. No expert command labels or demonstration weights.',
                    primary='Final actor versus frozen 9041; compare to fixed and demonstration-based PPO as secondary contrasts.',
                    selection='Final third iteration predetermined before confirmation; validation is descriptive.',
                    cap='Identical to PPO residual. Same sensor data, frame and 5-tick servo in all full simulations.',
                    source=cam.digest(__file__), panel=cam.digest(OUT/'cohorts.json'))
    cam.fix_json(OUT/'model_return_protocol.json', protocol)
    actor = cam.ActorCritic().to(device)
    all_files = []
    filename = None
    for it, _ in enumerate(TRAIN):
        dest = OUT / f'model_{it+1}.pt'
        all_files.extend(collect(it, filename))
        if not dest.exists():
            data = {}
            for path in all_files:
                with np.load(path) as chunk:
                    for k, a in chunk.items():
                        data.setdefault(k, []).append(a)
            data = run.tensors({k:np.concatenate(v) for k,v in data.items()},device)
            opt = torch.optim.AdamW(actor.parameters(),lr=(.0005 if it==0 else .00028))
            for epoch in range(16 if it==0 else 9):
                for idx in torch.randperm(len(data['state']), device=device).split(384):
                    opt.zero_grad()
                    loss = objective(actor, {k:v[idx] for k,v in data.items()})
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                    opt.step()
            run.save_weights(actor, dest)
        actor.load_state_dict(torch.load(dest,weights_only=True,map_location=device))
        filename = str(dest)
        print('model return stage',it+1,flush=True)
    cohorts = cam.prev.load(OUT/'cohorts.json')
    with ProcessPoolExecutor(max_workers=14, initializer=cam.single_thread) as pool:
        for name,panel in cohorts.items():
            run.eval_arm(pool,panel,name,'model_3')


if __name__=='__main__':
    main()
