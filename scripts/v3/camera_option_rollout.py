"""Real camera-navigation rollouts for semi-Markov option-value learning."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import refine_camera_route_reward as previous
from scripts.v3.train_fork_recovery import map_gaps, normalized
from marl.v3.direct_waypoint_q import _RAYS

cam, exp = previous.cam, previous.exp
OUT = cam.OUT.parent / 'camera_option_ddqn'
PARENT = previous.hist.PARENT
PASSAGE = previous.OUT / 'epoch_18.pt'
NAMES = ('passage', 'parent', 'corridor', 'advance')
DISCOUNT = .985  # per nominal 0.5 s
SAMPLES = np.array([.22, .45, .70, 1.00])
PIXELS = np.rint(13 + _RAYS[:, None] * SAMPLES[None, :, None] / .12).astype(int)
N_FEATURES = 40


class OptionQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(N_FEATURES, 80), nn.LayerNorm(80), nn.SiLU(),
                                   nn.Linear(80, 64), nn.SiLU())
        self.advantage = nn.Linear(64, len(NAMES))
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        h = self.trunk(x)
        advantage = self.advantage(h)
        return self.value(h) + advantage - advantage.mean(-1, keepdim=True)


@lru_cache(maxsize=8)
def qnet(path):
    net = OptionQ()
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return net.eval()


def references(obs, masks, base, drift, passage, parent):
    goal = obs[:3]
    d = np.linalg.norm(goal)
    unit = normalized(goal)
    speed = obs[3:6]
    maps = map_gaps(masks)
    x, y, z = PIXELS.transpose(2, 0, 1)
    gap = np.minimum(maps[0][y, x], maps[1][z, x])
    rays = obs[13:21].reshape(2, 4)
    # The forward camera line can cross adjacent branches in projection. Bias
    # the visible corridor towards both the annotation and the passage actor.
    alignment = _RAYS @ unit
    score = (1.60 * alignment + .95 * (_RAYS @ normalized(passage)) +
             3.0 * np.minimum(gap, .82).mean(1) + .65 * np.minimum(gap[:, :2], .60).min(1))
    particles = obs[21:56].reshape(5, 7)
    nearest = 2.0
    for p in particles[particles[:, 0] > 0]:
        nearest = min(nearest, np.linalg.norm(p[1:4]))
        relative = .72 * _RAYS - .5 * (speed + p[4:7])
        fraction = np.clip((relative @ p[1:4]) / np.maximum((relative ** 2).sum(1), 1.e-8), 0, 1)
        separation = np.linalg.norm(p[1:4] - fraction[:, None] * relative, axis=1)
        score -= 6. * np.maximum(.39 - separation, 0.)
    heading = _RAYS[score.argmax()]
    limit = max(.78, np.linalg.norm(base))
    corridor = cam.limited(min(.79, d) * heading - .24 * drift, limit)
    advance = cam.limited(min(.78, d) * normalized(.55 * normalized(parent) + .45 * unit) - .26 * drift, limit)
    refs = (passage, parent, corridor, advance)
    immediate = [min(m[13, 13] for m in maps)]
    for ref in refs:
        probe = np.rint(13 + (.15 * speed + ref) * np.array([[.4], [.75], [1.]]) / .12).astype(int).clip(0, 26)
        x, y, z = probe.T
        immediate.append(np.minimum(maps[0][y, x], maps[1][z, x]).min())
    features = np.r_[np.log1p(d) / 3., unit, speed / 1.5, speed @ unit, drift, drift @ unit,
                     obs[9:12], rays.min(1), rays.mean(1), immediate, nearest,
                     [ref @ unit for ref in refs], [np.linalg.norm(ref) for ref in refs],
                     np.linalg.norm(parent - passage), normalized(passage) @ heading]
    return refs, features, immediate


class Navigator:
    def __init__(self, mode, model, margin, rng):
        self.mode, self.model, self.margin, self.rng = mode, model, margin, rng
        self.prior = exp.Steering(cam.PRIOR)
        self.goal = None
        self.last_distance = None
        self.rate = .8
        self.stall = 0
        self.hold = 0
        self.option = 0
        self.count = np.zeros(len(NAMES), int)
        self.switches = 0
        self.history = []
        self.last_diag = None

    def choose(self, state, rule):
        if self.mode == 'fixed':
            return rule
        if self.mode == 'parent':
            return 1
        if self.mode == 'passage':
            return 0
        if self.mode == 'collect':
            if self.model is None or self.rng.random() < .45:
                # Randomised option trials with support for all four actions.
                if self.rng.random() < .25:
                    return rule
                return int(self.rng.integers(len(NAMES)))
        with torch.inference_mode():
            scores = qnet(self.model)(torch.from_numpy(state)).numpy()
        option = int(scores.argmax())
        return option if scores[option] - scores[0] > self.margin else 0

    def transform(self, obs, moves, masks, pos, goal):
        candidates = self.prior.transform(obs, moves, masks, pos, goal)
        base = candidates[cam.visual_choice(obs, candidates)]
        image, state = cam.observe(obs, masks, base, self.prior.drift)
        limit = max(.78, np.linalg.norm(base))
        with torch.inference_mode():
            def actor(path):
                mu, _ = cam.network(str(path))(torch.from_numpy(image[None]), torch.from_numpy(state[None]))
                return cam.limited(base + mu.numpy()[0], limit)
            passage, parent = actor(PASSAGE), actor(PARENT)
        refs, optical, gaps = references(obs, masks, base, self.prior.drift, passage, parent)
        distance = np.linalg.norm(obs[:3])
        measured = bool(obs[9:12].all())
        new_goal = self.goal is None or not np.array_equal(self.goal, goal)
        if new_goal:
            self.goal, self.last_distance, self.rate, self.stall = goal.copy(), None, .8, 0
        if measured and self.last_distance is not None:
            self.rate = .5 * self.rate + .5 * np.clip((self.last_distance - distance) / .5, -2., 2.)
            self.stall = self.stall + 1 if self.rate < .20 else 0
        self.last_distance = distance if measured else None
        feature = np.r_[optical, self.rate, min(self.stall / 6, 1.), float(new_goal),
                        np.linalg.norm(obs[6:9]), np.linalg.norm(obs[3:6])].astype(np.float32)
        if len(feature) != N_FEATURES:
            raise ValueError(f'Unexpected feature width {len(feature)}')
        # Reconsider every four reference updates, and immediately at a new
        # annotated fork. Each active option still reads the cameras each update.
        boundary = new_goal or self.hold == 0
        if boundary:
            rule = 0
            if measured and distance > .35:
                if gaps[1] < .24 and gaps[3] > gaps[1]:
                    rule = 2
                elif self.stall >= 2:
                    rule = 3 if gaps[4] >= .24 else 1
            action = self.choose(feature, rule)
            self.switches += int(bool(self.count.sum()) and action != self.option)
            self.option, self.hold = action, 4
            if self.mode == 'collect':
                self.history.append((feature, action))
        self.hold -= 1
        self.count[self.option] += 1
        self.last_diag = (self.rate, self.stall, gaps[1], distance)
        return np.broadcast_to(refs[self.option], moves.shape)


def rollout(job):
    index, split, mode, filename, margin, serial = job
    train = mode == 'collect'
    if train and split != 'train':
        raise ValueError('Replay collection requires training routes')
    row, team, flow = exp.nav.random_route(index, split)
    i = int(team[-1])
    policy = Navigator(mode, filename, margin, np.random.default_rng([8731, index, serial]))
    geo = float(row['length_mm'][i])
    elapsed = near = 0.
    samples, tail = [], []

    def transform(*args):
        old = len(policy.history)
        moves = policy.transform(*args)
        if train and len(policy.history) != old:
            samples.append((geo, elapsed, near))
        if mode in ('parent', 'passage') and split == 'train':
            tail.append(policy.last_diag)
        return moves

    def measure(env, info, distance, velocity):
        nonlocal geo, elapsed, near
        geo, elapsed = float(distance[i]), float(env.elapsed_s)
        _, radius, radial, _ = env.transport.coordinates(env.positions_mm[i:i+1], env.edges[i:i+1], env.solution)
        clearance = float(radius[0] - radial[0] - env.body_radius[i])
        near += max(0., .22 - clearance) / .22 * float(info['step_duration_s'])

    result, _, _ = exp.nav.episode(row, flow, team, 'rule', 12, None, exp.nav.SEED + index,
                                    first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.50,
                                    candidate_transform=transform, on_physics=measure if train else None)
    ending = result['ending']
    if ending not in ('success', 'collision', 'timeout', 'lost') or result['safe'] != (ending == 'success'):
        raise ValueError(f'Unexpected ending {ending}')
    rec = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'], start=row['starts'][i],
               target=row['targets'][i], flow=flow, ending=ending, time_s=result['time_s'], actual_s=result['elapsed_s'],
               decisions=int(policy.count.sum()), option_counts=policy.count.tolist(), switches=policy.switches)
    if tail:
        last = np.array(tail[-10:])
        rec['last10'] = dict(rate=float(last[:, 0].mean()), stalled=float((last[:, 1] >= 2).mean()),
                             passage_gap=float(last[:, 2].mean()), marker_distance=float(last[-1, 3]))
    if not train:
        return rec, {}
    # Distances, near-wall dwell and terminal outcome belong only to replay rewards.
    steps = np.diff(np.array(samples + [(geo, elapsed, near)]), axis=0)
    reward = -.40 * steps[:, 0] - .035 * steps[:, 1] - .50 * steps[:, 2]
    reward[-1] += {'success': 12., 'collision': -14., 'lost': -14., 'timeout': -10.}[ending]
    discount = DISCOUNT ** (steps[:, 1] / .5)
    discount[-1] = 0.
    x, a = zip(*policy.history)
    x = np.stack(x)
    return rec, dict(s=x, a=np.array(a, np.int64), r=reward.astype(np.float32),
                     discount=discount.astype(np.float32), next=np.concatenate((x[1:], x[-1:])))
