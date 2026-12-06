"""Learn a camera-only residual reference. Route geometry supplies training labels only."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marl.v3.local_camera import references
from marl.v3.navigation_controls import visual_choice
from scripts.v3 import fork_visual_policy_search as prev
from scripts.v3.full_navigation_episode import Carrot

OUT = prev.nav.OUT / 'camera_residual_policy'
PRIOR = prev.load(prev.OUT / 'replication/protocol.json')['candidate']['weights']
WIDTH = 3 + 1 + 3 + 3 + 3 + 1 + 3 + 3 + 35
STD = .16


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.SiLU(),
                                     nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten())
        self.trunk = nn.Sequential(nn.Linear(384 + WIDTH, 128), nn.LayerNorm(128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU())
        self.actor = nn.Linear(96, 3)
        self.critic = nn.Linear(96, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, image, state):
        z = self.trunk(torch.cat([self.encoder(image.float()), state], 1))
        return self.actor(z), self.critic(z).flatten()


@lru_cache(maxsize=3)
def network(filename):
    m = ActorCritic()
    m.load_state_dict(torch.load(filename, weights_only=True, map_location='cpu'))
    return m.eval()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fix_json(path, record):
    if path.exists() and prev.load(path) != json.loads(json.dumps(record)):
        raise ValueError(f'Existing experiment differs at {path}')
    prev.save(path, record)


def limited(v, maximum):
    return v * min(1., maximum / max(1.e-8, np.linalg.norm(v)))


def observe(obs, masks, base, drift):
    d = np.linalg.norm(obs[:3])
    state = np.r_[obs[:3] / max(d, 1.e-5), np.log1p(d)/4., obs[3:12], obs[12],
                  base, drift, np.clip(obs[21:56], -4., 4.)].astype(np.float32)
    return masks[:, 1::3, 1::3].astype(np.uint8), state


def run_episode(job):
    index, split, mode, filename, serial = job
    annotated = mode in ('expert', 'baseline_labels', 'mixed_labels', 'dagger')
    stochastic = mode == 'explore'
    if (annotated or stochastic) and split != 'train':
        raise ValueError('Training-only callback on an evaluation case')
    row, team, flow = prev.nav.random_route(index, split)
    i = int(team[-1])
    actor = network(filename) if filename else None
    rng = np.random.default_rng([419, index, serial])
    prior = prev.Steering(PRIOR if mode != 'fixed' else prev.INITIAL)
    if annotated:
        scene, _ = prev.nav.scene_graph(json.dumps(row['task'], sort_keys=True))
        guide = Carrot(scene.geometry[row['paths'][i]])
    normal = np.array([0., 0., 1.])
    images, states, labels, actions, values, distances = [], [], [], [], [], []
    current_geo = row['length_mm'][i]
    n = 0

    def physics(env, info, geo, velocity):
        nonlocal current_geo
        current_geo = float(geo[i])

    def transform(obs, moves, masks, pos, goal):
        nonlocal n, normal
        n += 1
        options = prior.transform(obs, moves, masks, pos, goal)
        base = options[visual_choice(obs, options)]
        if mode in ('fixed', 'prior'):
            return options
        # A zero actor is exactly the registered 9041 policy; all policies share the original servo.
        maximum = max(.78, np.linalg.norm(base))
        image, state = observe(obs, masks, base, prior.drift)
        if annotated:
            delta = guide(pos) - pos
            options, normal = references(delta, normal, 12)
            projected = obs.copy()
            projected[:3] = delta
            target = limited(options[visual_choice(projected, options)], maximum)
            labels.append(target - base)
        if annotated or stochastic:
            images.append(image)
            states.append(state)
        residual = np.zeros(3)
        if actor is not None:
            with torch.inference_mode():
                mean, value = actor(torch.from_numpy(image[None]), torch.from_numpy(state[None]))
            residual = mean.numpy()[0]
            if stochastic:
                residual = rng.normal(residual, STD).astype(np.float32)
                actions.append(residual)
                values.append(value.item())
                distances.append(current_geo)
        if annotated and (mode == 'expert' or (mode == 'mixed_labels' and rng.random() < .5)):
            residual = labels[-1]
        vector = limited(base + residual, maximum)
        return np.broadcast_to(vector, moves.shape)

    result, _, _ = prev.nav.episode(row, flow, team, 'rule', 12, None, prev.nav.SEED + index,
                                   first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.5,
                                   candidate_transform=transform, on_physics=physics if stochastic else None)
    assert result['safe'] == (result['ending'] == 'success')
    rec = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
               start=row['starts'][i], target=row['targets'][i], flow=flow, ending=result['ending'],
               time_s=result['time_s'], actual_s=result['elapsed_s'], decisions=n)
    data = {}
    if annotated or stochastic:
        data.update(image=np.array(images), state=np.array(states, np.float32))
    if annotated:
        data['target'] = np.array(labels, np.float32)
    if stochastic:
        reward = np.clip(-np.diff(distances + [current_geo]), -1., 1.) * .25 - .02
        reward[-1] += 8. if rec['ending'] == 'success' else -9.
        # Discounted on-policy returns and generalized advantage estimates.
        adv = np.zeros_like(reward)
        v = np.r_[values, 0.]
        residuals = reward + .99 * v[1:] - v[:-1]
        last = 0.
        for t in reversed(range(len(adv))):
            last = residuals[t] + .99 * .95 * last
            adv[t] = last
        data.update(action=np.array(actions, np.float32), advantage=adv.astype(np.float32),
                    returns=(adv + values).astype(np.float32))
    return rec, data


def single_thread():
    torch.set_num_threads(1)


def batch(indexed_jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=single_thread) as pool:
        results = list(pool.map(run_episode, indexed_jobs, chunksize=2))
    rows = [r for r, _ in results]
    first = results[0][1]
    arrays = {key: np.concatenate([d[key] for _, d in results]) for key in first}
    return rows, arrays


def demonstration(start, count, prefix, filename=None, workers=18):
    OUT.mkdir(exist_ok=True)
    for j in range(start, start + count, 96):
        path = OUT / f'{prefix}_{j}.npz'
        if path.exists():
            continue
        jobs = []
        for idx in range(j, min(j + 96, start + count)):
            modes = ('baseline_labels', 'expert', 'mixed_labels')
            mode = 'dagger' if filename else modes[(idx // 9 + idx % 9) % 3]
            jobs.append((idx, 'train', mode, filename, 0))
        rows, data = batch(jobs, workers)
        prev.save(path.with_suffix('.json'), rows)
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream, **data)
        os.replace(path.with_suffix('.tmp'), path)
        print(prefix, j, len(rows), len(data['target']), flush=True)


if __name__ == '__main__':
    demonstration(3140000, 1248, 'demo')
