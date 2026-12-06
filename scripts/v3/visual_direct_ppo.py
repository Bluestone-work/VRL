"""Pure continuous 3-D displacement visual Actor-Critic and anchored PPO trainer.

Inference uses strictly camera-derived inputs (biplane multi-scale silhouettes,
cardinal and 26-direction stereo corridor rays, delayed camera velocity,
command-aligned flow drift, own previous action, moving particle tracks, and the
registered fork/target annotation) and outputs three continuous coordinates
directly without any guide, reference displacement, or candidate selector.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from marl.v3.waypoint_dqn import clearance_costs
from scripts.v3 import refine_continuous_obstacle_avoidance as study
from scripts.v3 import train_direct_visual_ppo as base_direct


rp, nav, old, previous = study.rp, study.nav, study.old, study.previous
PERIOD = previous.PERIOD
MAX_OFFSET_MM = study.MAX_OFFSET_MM
HISTORY = 3
N_VEC = 7
N_PARTICLES = previous.SLOTS
PARTICLE_DIM = 12
N_RAYS = 8
N_SCALARS = 6


def _build_cube_table():
    tuples = [
        (ix, iy, iz)
        for ix in (-1, 0, 1)
        for iy in (-1, 0, 1)
        for iz in (-1, 0, 1)
        if (ix, iy, iz) != (0, 0, 0)
    ]
    tuple_to_id = {t: i for i, t in enumerate(tuples)}
    dirs = np.asarray(tuples, dtype=np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = np.arange(1, 13, dtype=np.float64) * 0.12
    cross = np.array([-0.08, 0.0, 0.08], dtype=np.float64)
    pixels = []
    for axes in ((0, 1), (0, 2)):
        proj = dirs[:, axes]
        pnorm = np.linalg.norm(proj, axis=1, keepdims=True)
        normal = np.zeros_like(proj)
        nonzero = pnorm[:, 0] > 1.0e-6
        normal[nonzero] = np.column_stack((-proj[nonzero, 1], proj[nonzero, 0])) / pnorm[nonzero]
        normal[~nonzero, 0] = 1.0
        offsets = (
            proj[:, None, None, :] * radii[None, :, None, None]
            + normal[:, None, None, :] * cross[None, None, :, None]
        )
        scaled = offsets / 0.04
        if np.min(np.abs(np.abs(scaled) % 1.0 - 0.5)) <= 1.0e-4:
            raise ValueError('Half-integer pixel coordinate would break reflection symmetry')
        x, y = np.rint(40.0 + scaled).astype(int).transpose(3, 0, 1, 2)
        if x.min() < 0 or x.max() >= 81 or y.min() < 0 or y.max() >= 81:
            raise ValueError('Cube ray pixel sample out of 81x81 local mask bounds')
        pixels.append(y * 81 + x)

    sym_perms = {}
    ray_perms = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                for swap in (False, True):
                    src = []
                    for tx, ty, tz in tuples:
                        ux, uy, uz = (tx, tz, ty) if swap else (tx, ty, tz)
                        orig = (sx * ux, sy * uy, sz * uz)
                        src.append(tuple_to_id[orig])
                    sym_perms[(sx, sy, sz, swap)] = np.asarray(src, dtype=np.int64)

                    r = np.arange(8, dtype=np.int64)
                    if sx < 0:
                        r[[0, 1]] = r[[1, 0]]
                        r[[4, 5]] = r[[5, 4]]
                    if sy < 0:
                        r[[2, 3]] = r[[3, 2]]
                    if sz < 0:
                        r[[6, 7]] = r[[7, 6]]
                    if swap:
                        r = np.concatenate((r[4:8], r[0:4]))
                    ray_perms[(sx, sy, sz, swap)] = r

    return dirs.astype(np.float32), np.stack(pixels), sym_perms, ray_perms


CUBE_DIRS, CUBE_PIXELS, CUBE_SYM_PERMS, RAY_SYM_PERMS = _build_cube_table()
N_CUBE = len(CUBE_DIRS)
VIEW_IDX = np.arange(2)[:, None, None, None]
EGO_DIM = 3 * N_VEC + 3 + N_RAYS + N_CUBE + N_SCALARS
FRAME_DIM = EGO_DIM + N_PARTICLES * PARTICLE_DIM
IMAGE_CHANNELS = 2 * (HISTORY + 1)


def decode_offset(latent):
    return MAX_OFFSET_MM * latent * (1.0 + latent.square().sum(dim=-1, keepdim=True)).rsqrt()


def decode_offset_np(latent):
    latent = np.asarray(latent, dtype=np.float32)
    return (MAX_OFFSET_MM * latent / np.sqrt(1.0 + float(latent @ latent))).astype(np.float32)


def encode_offset_np(move):
    scaled = np.asarray(move, dtype=np.float32) / MAX_OFFSET_MM
    scaled = rp.cam.limited(scaled, 0.94)
    return (scaled / np.sqrt(max(1.0 - float(scaled @ scaled), 1.0e-6))).astype(np.float32)


def corridor_reach(masks):
    covered = masks.reshape(2, -1)[VIEW_IDX, CUBE_PIXELS]
    open_ray = (covered.sum(axis=-1) >= 2).all(axis=0)
    return np.logical_and.accumulate(open_ray, axis=1).mean(axis=1, dtype=np.float32)


class VisualCameraState:
    """Builds strictly camera-derived multi-scale visual and kinematic history."""

    def __init__(self):
        self.coarse_frames = deque(maxlen=HISTORY)
        self.state_frames = deque(maxlen=HISTORY)
        self.drift = np.zeros(3, dtype=np.float32)
        self.prev_pos = None
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.goal = None
        self.last_dist = None
        self.stall = 0

    def record_action(self, move):
        self.prev_action = np.asarray(move, dtype=np.float32).copy()

    def observe(self, obs, masks, pos, goal):
        raw = np.asarray(obs[:previous.FEATURE_COUNT], dtype=np.float32)
        pos64 = np.asarray(pos, dtype=np.float64)
        goal64 = np.asarray(goal, dtype=np.float64)
        masks_u8 = np.asarray(masks, dtype=np.uint8)

        valid = bool(raw[9:12].all())
        vel_raw = raw[3:6]
        cmd_raw = raw[6:9]
        inst = np.clip(vel_raw - previous.SPEED * cmd_raw, -1.5, 1.5) if valid else np.zeros(3, np.float32)
        if valid:
            self.drift = 0.72 * self.drift + 0.28 * inst
        else:
            self.drift *= 0.93

        goal_vec = raw[:3]
        dist = float(np.linalg.norm(goal_vec))
        g_dir = goal_vec / max(dist, 1.0e-6)

        new_goal = self.goal is None or not np.allclose(self.goal, goal64, atol=1.0e-5, rtol=0.0)
        if new_goal:
            self.goal = goal64.copy()
            self.last_dist = None
            self.stall = 0
        if valid and self.last_dist is not None:
            self.stall = self.stall + 1 if (self.last_dist - dist) < 0.10 else 0
        self.last_dist = dist if valid else None

        step_disp = (
            np.zeros(3, dtype=np.float32)
            if self.prev_pos is None
            else (pos64 - self.prev_pos).astype(np.float32)
        )
        self.prev_pos = pos64.copy()

        vectors = np.concatenate((
            g_dir,
            np.clip(vel_raw / previous.SPEED, -3.0, 3.0),
            np.clip(cmd_raw, -1.5, 1.5),
            np.clip(self.drift / previous.SPEED, -2.0, 2.0),
            np.clip(inst / previous.SPEED, -2.0, 2.0),
            np.clip(step_disp / MAX_OFFSET_MM, -2.5, 2.5),
            np.clip(self.prev_action / MAX_OFFSET_MM, -1.5, 1.5),
        )).astype(np.float32)

        measured_axes = np.clip(raw[9:12], 0.0, 1.0).astype(np.float32)
        rays = np.clip(raw[13:21] / 1.6, 0.0, 1.0).astype(np.float32)
        reach = corridor_reach(masks_u8)
        scalars = np.array([
            np.log1p(dist) / 4.0,
            min(dist, 2.0) / 2.0,
            float(valid),
            float(np.clip(raw[12], 0.0, 1.0)),
            float(new_goal),
            min(self.stall / 6.0, 1.0),
        ], dtype=np.float32)

        particles = np.zeros((N_PARTICLES, PARTICLE_DIM), dtype=np.float32)
        for idx, slot in enumerate(raw[21:56].reshape(N_PARTICLES, 7)):
            if slot[0] > 0.0:
                offset = slot[1:4]
                p_vel = vel_raw + slot[4:7]
                fut = offset + PERIOD * p_vel
                p_dist = float(np.linalg.norm(offset))
                closing = -float(offset @ p_vel) / (max(p_dist, 1.0e-4) * previous.SPEED)
                particles[idx, 0:3] = np.clip(offset, -3.0, 3.0)
                particles[idx, 3:6] = np.clip(p_vel / previous.SPEED, -3.0, 3.0)
                particles[idx, 6:9] = np.clip(fut, -3.0, 3.0)
                particles[idx, 9] = 1.0
                particles[idx, 10] = min(p_dist, 3.0) / 3.0
                particles[idx, 11] = float(np.clip(closing, -2.5, 2.5))

        frame = np.concatenate((vectors, measured_axes, rays, reach, scalars, particles.ravel()))
        if frame.shape != (FRAME_DIM,) or not np.isfinite(frame).all():
            raise ValueError(f'Invalid camera state frame: {frame.shape}')

        coarse_u8 = masks_u8.reshape(2, 27, 3, 27, 3).sum(axis=(2, 4), dtype=np.uint8)
        fine_u8 = (masks_u8[:, 27:54, 27:54] * 9).astype(np.uint8)

        self.coarse_frames.append(coarse_u8)
        self.state_frames.append(frame)
        c_hist = [self.coarse_frames[0]] * (HISTORY - len(self.coarse_frames)) + list(self.coarse_frames)
        s_hist = [self.state_frames[0]] * (HISTORY - len(self.state_frames)) + list(self.state_frames)
        image_u8 = np.concatenate((*c_hist, fine_u8), axis=0)
        state_seq = np.stack(s_hist, axis=0)
        return image_u8, state_seq


def mirror_batch(image, state, action=None, *, sx=1, sy=1, sz=1, swap=False):
    """Apply one of the 16 exact 3-D biplane symmetries (reflections + YZ swap)."""
    device = state.device
    signs = torch.tensor([sx, sy, sz], dtype=state.dtype, device=device)
    order = [0, 2, 1] if swap else [0, 1, 2]

    def xform_vec(v):
        return (v * signs)[..., order]

    b = image.shape[0]
    planes = image.reshape(b, HISTORY + 1, 2, 27, 27)
    if sx < 0:
        planes = planes.flip(-1)
    v0 = planes[:, :, 0].flip(-2) if sy < 0 else planes[:, :, 0]
    v1 = planes[:, :, 1].flip(-2) if sz < 0 else planes[:, :, 1]
    img_out = torch.stack((v1, v0) if swap else (v0, v1), dim=2).reshape_as(image)

    st = state.clone()
    vecs = st[:, :, :3 * N_VEC].reshape(b, HISTORY, N_VEC, 3)
    st[:, :, :3 * N_VEC] = xform_vec(vecs).reshape(b, HISTORY, 3 * N_VEC)

    axes_slice = slice(3 * N_VEC, 3 * N_VEC + 3)
    st[:, :, axes_slice] = st[:, :, axes_slice][..., order]

    ray_start = 3 * N_VEC + 3
    ray_perm = torch.as_tensor(RAY_SYM_PERMS[(sx, sy, sz, swap)], device=device)
    st[:, :, ray_start:ray_start + N_RAYS] = st[:, :, ray_start:ray_start + N_RAYS].index_select(-1, ray_perm)

    cube_start = ray_start + N_RAYS
    cube_perm = torch.as_tensor(CUBE_SYM_PERMS[(sx, sy, sz, swap)], device=device)
    st[:, :, cube_start:cube_start + N_CUBE] = st[:, :, cube_start:cube_start + N_CUBE].index_select(-1, cube_perm)

    part_start = EGO_DIM
    parts = st[:, :, part_start:].reshape(b, HISTORY, N_PARTICLES, PARTICLE_DIM)
    p_vecs = parts[:, :, :, :9].reshape(b, HISTORY, N_PARTICLES, 3, 3)
    parts[:, :, :, :9] = xform_vec(p_vecs).reshape(b, HISTORY, N_PARTICLES, 9)
    st[:, :, part_start:] = parts.reshape(b, HISTORY, N_PARTICLES * PARTICLE_DIM)

    if action is None:
        return img_out, st
    return img_out, st, xform_vec(action)


class StreamBranch(nn.Module):
    """Independent visual + PointNet particle + temporal trunk for Actor or Critic."""

    def __init__(self, out_dim, final_gain):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 24, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(),
            nn.Linear(48 * 4 * 4, 160), nn.LayerNorm(160), nn.SiLU(),
        )
        self.point = nn.Sequential(
            nn.Linear(PARTICLE_DIM, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
        )
        self.frame = nn.Sequential(
            nn.Linear(EGO_DIM + 64, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(160 + HISTORY * 128, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 160), nn.SiLU(),
            nn.Linear(160, out_dim),
        )
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(module.weight, np.sqrt(2.0))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.trunk[-1].weight, final_gain)
        nn.init.zeros_(self.trunk[-1].bias)

    def forward(self, image_u8, state):
        vis = self.vision(image_u8.float() * (1.0 / 9.0))
        b = state.shape[0]
        ego = state[:, :, :EGO_DIM]
        parts = state[:, :, EGO_DIM:].reshape(b, HISTORY, N_PARTICLES, PARTICLE_DIM)
        mask = parts[:, :, :, 9:10]
        emb = self.point(parts) * mask
        p_sum = emb.sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
        p_max = (emb + (mask - 1.0) * 1.0e4).amax(dim=2)
        p_max = torch.where(mask.sum(dim=2) > 0.0, p_max, torch.zeros_like(p_max))
        per_frame = self.frame(torch.cat((ego, p_sum, p_max), dim=-1))
        return self.trunk(torch.cat((vis, per_frame.flatten(1)), dim=1))


class VisualDirectActorCritic(nn.Module):
    def __init__(self, init_log_std=-2.35):
        super().__init__()
        self.actor_net = StreamBranch(3, 0.02)
        self.critic_net = StreamBranch(1, 1.0)
        self.log_std = nn.Parameter(torch.full((3,), float(init_log_std)))

    def act_mean(self, image_u8, state):
        return self.actor_net(image_u8, state)

    def value(self, image_u8, state):
        return self.critic_net(image_u8, state).squeeze(-1)

    def forward(self, image_u8, state):
        return self.act_mean(image_u8, state), self.value(image_u8, state)

    def std(self):
        return self.log_std.clamp(-2.95, -1.95).exp()


@lru_cache(maxsize=2)
def frozen_model(path):
    model = VisualDirectActorCritic()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def step_rewards(marks, elapsed, remaining, exposure, initial, ending):
    measured = np.asarray(marks + [(elapsed, remaining, exposure)], dtype=np.float64)
    duration, delta_rem, cost = np.diff(measured, axis=0).T
    if np.any(duration <= 0.0):
        raise ValueError('Decision duration must be strictly positive')
    local_prog = 0.20 * np.clip(-delta_rem, -1.0, 1.0)
    potential = 2.5 * np.clip(1.0 - measured[:, 1] / max(initial, 1.0), -1.0, 1.0)
    reward = (local_prog + np.diff(potential) - 0.035 * duration - cost).astype(np.float32)
    terminal = {'success': 8.0, 'collision': -9.0, 'timeout': -4.5, 'lost': -8.0}
    reward[-1] += terminal[ending]
    return reward, duration.astype(np.float32)


def rollout(job):
    case, split, count, seed, serial, path, stochastic = job
    if stochastic and split != 'train':
        raise ValueError('Stochastic exploration is restricted to training routes')
    row, team, flow = study.scenario(case, split, count)
    cluster = int(team[-1])
    model = frozen_model(str(path))
    noise = model.std().detach().numpy()
    rng = np.random.default_rng([seed, serial, case['index'], count])
    camera = VisualCameraState()
    images, states, actions, values, marks, logprobs = [], [], [], [], [], []
    initial = float(row['length_mm'][cluster])
    elapsed, remaining, exposure = 0.0, initial, 0.0
    decisions = 0

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal decisions
        img_u8, state_seq = camera.observe(obs, masks, pos, goal)
        img_t = torch.from_numpy(img_u8[None])
        st_t = torch.from_numpy(state_seq[None])
        if stochastic:
            mean_t, val_t = model(img_t, st_t)
            latent = mean_t[0].numpy()
            jitter = rng.standard_normal(3).astype(np.float32)
            latent = latent + noise * jitter
            images.append(img_u8)
            states.append(state_seq)
            actions.append(latent)
            values.append(float(val_t[0].item()))
            logprobs.append(float(-0.5 * (jitter @ jitter) - np.log(noise).sum()))
            marks.append((elapsed, remaining, exposure))
        else:
            latent = model.act_mean(img_t, st_t)[0].numpy()
        move = decode_offset_np(latent)
        camera.record_action(move)
        decisions += 1
        return move

    def physics(env, info, distances, _velocity):
        nonlocal elapsed, remaining, exposure
        elapsed, remaining = float(env.elapsed_s), float(distances[cluster])
        if stochastic:
            _, radius, radial, _ = env.transport.coordinates(
                env.positions_mm[:2], env.edges[:2], env.solution
            )
            wall, particle = clearance_costs(env, 2, radius - radial - env.body_radius[:2])[:, cluster]
            exposure += info['step_duration_s'] * (0.85 * wall + 1.35 * particle)

    result, _, _ = nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        reference_policy=policy, on_physics=physics if stochastic else None,
    )
    ending = result['ending']
    if ending not in old.END_REWARD or decisions != sum(result['action_counts'][cluster]):
        raise ValueError(f'Unexpected termination or missing policy decisions: {case["index"]}')
    record = dict(
        **case, obstacles=count, ending=ending, actual_s=result['elapsed_s'],
        time_s=result['time_s'], wall_s=result['wall_s'], particle_s=result['particle_s'],
        particle_events=result['particle_events'], decisions=decisions, initial_route_mm=initial,
    )
    if not stochastic:
        return record, None
    reward, duration = step_rewards(marks, elapsed, remaining, exposure, initial, ending)
    estimates = np.asarray(values, dtype=np.float32)
    advantage = old.advantages(reward, estimates, duration)
    record['reward'] = float(reward.sum())
    return record, dict(
        image=np.asarray(images, dtype=np.uint8),
        state=np.asarray(states, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        logp=np.asarray(logprobs, dtype=np.float32),
        advantage=advantage.astype(np.float32),
        returns=(advantage + estimates).astype(np.float32),
    )


def fit_ppo(model, anchor, actor_opt, critic_opt, batches, gpu_rng, device, *,
            critic_only=False, anchor_coef=1.0):
    img = torch.as_tensor(np.concatenate([b['image'] for b in batches]), device=device, dtype=torch.uint8)
    st = torch.as_tensor(np.concatenate([b['state'] for b in batches]), device=device, dtype=torch.float32)
    act = torch.as_tensor(np.concatenate([b['action'] for b in batches]), device=device, dtype=torch.float32)
    old_logp = torch.as_tensor(np.concatenate([b['logp'] for b in batches]), device=device, dtype=torch.float32)
    adv = torch.as_tensor(np.concatenate([b['advantage'] for b in batches]), device=device, dtype=torch.float32)
    ret = torch.as_tensor(np.concatenate([b['returns'] for b in batches]), device=device, dtype=torch.float32)

    n = len(act)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.0e-6)

    if critic_only:
        c_losses = []
        for _ in range(6):
            for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
                v = model.value(img[idx], st[idx])
                c_loss = F.smooth_l1_loss(v, ret[idx])
                critic_opt.zero_grad()
                c_loss.backward()
                nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                critic_opt.step()
                c_losses.append(c_loss.detach().item())
        return 0, float(np.mean(c_losses))

    with torch.no_grad():
        anchor_moves = torch.cat([
            decode_offset(anchor.act_mean(img[idx], st[idx]))
            for idx in torch.arange(n, device=device).split(512)
        ])

    actor_epochs, losses = 0, []
    kl_exceeded = False
    for epoch in range(4):
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            v = model.value(img[idx], st[idx])
            c_loss = F.smooth_l1_loss(v, ret[idx])
            critic_opt.zero_grad()
            c_loss.backward()
            nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
            critic_opt.step()

            if not kl_exceeded:
                mu = model.act_mean(img[idx], st[idx])
                std = model.std()
                logp = -0.5 * ((act[idx] - mu) / std).square().sum(1) - std.log().sum()
                ratio = (logp - old_logp[idx]).clamp(-8.0, 8.0).exp()
                kl = ((ratio - 1.0) - ratio.log()).mean()
                if kl.detach().item() > 0.035:
                    kl_exceeded = True
                    continue
                surr = torch.minimum(ratio * adv[idx], ratio.clamp(0.86, 1.14) * adv[idx])
                trust = F.mse_loss(decode_offset(mu), anchor_moves[idx])
                reg = 1.0e-4 * mu.square().sum(1).mean()
                a_loss = -surr.mean() + anchor_coef * trust + reg
                actor_opt.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(model.actor_net.parameters()) + [model.log_std], 0.65
                )
                actor_opt.step()
                losses.append(a_loss.detach().item())
        if not kl_exceeded:
            actor_epochs = epoch + 1
    return actor_epochs, float(np.mean(losses)) if losses else 0.0


def save_weights(model, path):
    tmp = path.with_suffix('.tmp')
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def evaluate(pool, cases, out_dir, seed, path, stage):
    jobs = [
        (case, 'test', count, seed, 0, path, False)
        for case in cases
        for count in previous.COUNTS
    ]
    rows = [record for record, _ in pool.map(rollout, jobs, chunksize=1)]
    groups = {count: rows[i::2] for i, count in enumerate(previous.COUNTS)}
    for records in groups.values():
        rp.prior.old.checked(records, cases)
    rp.exp.save(out_dir / f'{stage}_routes.json', groups)
    return groups


def subset_validation_score(groups, n_cases):
    sub = {c: rows[:n_cases] for c, rows in groups.items()}
    return old.validation_score(sub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--initial-weights', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=300_000)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--routes-per-update', type=int, default=80)
    parser.add_argument('--warmup-updates', type=int, default=2)
    parser.add_argument('--anchor-coef', type=float, default=1.5)
    parser.add_argument('--actor-lr', type=float, default=3.5e-5)
    parser.add_argument('--critic-lr', type=float, default=2.5e-4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--report-every', type=int, default=50_000)
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    torch.manual_seed(args.seed)

    panel = rp.exp.load(previous.PANEL)
    fresh = rp.exp.load(args.fresh_panel)
    base_direct.audit(panel, fresh)

    old_ids = rp.exp.load(args.original / 'protocol.json')['validation_indices']
    val_map = {c['index']: c for c in panel['validation']}
    validation = [val_map[i] for i in old_ids[:4 if args.smoke else 96]]
    test = panel['test'][:4] if args.smoke else panel['test']
    if args.smoke:
        fresh = fresh[:4]

    rp.cam.fix_json(args.out / 'protocol.json', dict(
        learner='on-policy anchored PPO with decoupled multi-scale biplane CNN actor-critic',
        mode='visual_cnn_direct',
        seed=args.seed,
        requested_decisions=args.steps,
        period_s=PERIOD,
        max_offset_mm=MAX_OFFSET_MM,
        actor_input='multi-scale biplane masks (3-frame coarse + fine fovea), command-aligned flow drift, '
                    'cardinal + 26-dir 3D stereo rays, moving particle tracks, local annotated goal',
        policy_action='three continuous coordinates, no guide/ref displacement/candidate selector',
        validation_96=[r['index'] for r in validation],
        validation_48=[r['index'] for r in validation[:min(48, len(validation))]],
        test=len(test),
        fresh=len(fresh),
        source=rp.cam.digest(__file__),
        simulator=rp.cam.digest(nav.__file__),
        panel=rp.cam.digest(previous.PANEL),
        fresh_panel=rp.cam.digest(args.fresh_panel),
        initial_weights=rp.cam.digest(args.initial_weights),
        device=args.device,
        routes_per_update=args.routes_per_update,
        warmup_updates=args.warmup_updates,
        anchor_coef=args.anchor_coef,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        validation_interval=args.report_every,
        selection='best validation_96 (192 episodes) including initial checkpoint; safe arrivals, collisions, scored time',
    ))

    state_path = args.out / 'training_state.pt'
    rng = np.random.default_rng(args.seed)
    start_clock = time.monotonic()
    device = torch.device(args.device)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        ranked = panel['train']
        model = VisualDirectActorCritic().to(device)
        model.load_state_dict(torch.load(args.initial_weights, map_location=device, weights_only=True))
        anchor = VisualDirectActorCritic().to(device)
        anchor.load_state_dict(torch.load(args.initial_weights, map_location=device, weights_only=True))
        anchor.eval()

        actor_opt = torch.optim.AdamW(
            list(model.actor_net.parameters()) + [model.log_std], lr=args.actor_lr, eps=1.0e-5
        )
        critic_opt = torch.optim.AdamW(model.critic_net.parameters(), lr=args.critic_lr, eps=1.0e-5)
        gpu_rng = torch.Generator(device=device).manual_seed(args.seed)

        total, serial, last_val, best = 0, 0, 0, None
        latest = args.out / 'latest.pt'
        if state_path.exists():
            saved = torch.load(state_path, weights_only=False, map_location=device)
            model.load_state_dict(saved['model'])
            actor_opt.load_state_dict(saved['actor_opt'])
            critic_opt.load_state_dict(saved['critic_opt'])
            gpu_rng.set_state(saved['gpu_rng'].cpu())
            rng.bit_generator.state = saved['routes_rng']
            total, serial, last_val, best = (saved[k] for k in ('total', 'serial', 'last_val', 'best'))

        if best is None:
            init_ckpt = args.out / 'checkpoint_0000000.pt'
            save_weights(model, init_ckpt)
            groups = evaluate(pool, validation, args.out, args.seed, init_ckpt, 'validation_0000000')
            score_96 = old.validation_score(groups)
            score_48 = subset_validation_score(groups, min(48, len(validation)))
            best = dict(decisions=0, score=score_96, score_48=score_48, file=init_ckpt.name)
            rp.exp.save(args.out / 'selection.json', best)
            print('Initial validation', best, flush=True)

        save_weights(model, latest)
        started_at = total

        while total < args.steps:
            serial += 1
            indices = rng.choice(len(ranked), size=args.routes_per_update, replace=False)
            scheduled = [
                ({k: ranked[i][k] for k in rp.exp.ID}, previous.COUNTS[j % 2])
                for j, i in enumerate(indices)
            ]
            rollout_weights = args.out / f'rollout_{serial:05}.pt'
            save_weights(model, rollout_weights)
            jobs = [
                (case, 'train', count, args.seed, serial, rollout_weights, True)
                for case, count in scheduled
            ]
            results = list(pool.map(rollout, jobs, chunksize=1))
            rollout_weights.unlink()

            records, batches = zip(*results)
            delta = sum(r['decisions'] for r in records)
            if delta != sum(len(b['action']) for b in batches):
                raise ValueError('Decision count mismatch')

            critic_only = serial <= args.warmup_updates
            progress_frac = min(max(total / max(args.steps, 1), 0.0), 1.0)
            cur_actor_lr = args.actor_lr * (0.3 + 0.35 * (1.0 + np.cos(np.pi * progress_frac)))
            for pg in actor_opt.param_groups:
                pg['lr'] = float(cur_actor_lr)
            epochs, loss = fit_ppo(
                model, anchor, actor_opt, critic_opt, batches, gpu_rng, device,
                critic_only=critic_only, anchor_coef=args.anchor_coef,
            )
            total += delta
            save_weights(model, latest)

            histogram = dict(Counter(r['ending'] for r in records))
            rate = (total - started_at) / max(time.monotonic() - start_clock, 0.001)
            log = dict(
                update=serial, critic_warmup=critic_only, decisions=total, new_decisions=delta,
                episodes=len(records), throughput=round(rate, 2), endings=histogram,
                loss=loss, epochs=epochs, std=[round(float(x), 4) for x in model.std().detach().cpu()],
                mean_reward=float(np.mean([r['reward'] for r in records])),
            )
            with (args.out / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(log) + '\n')
            rp.exp.save(args.out / 'progress.json', log)
            print(log, flush=True)

            due = total // args.report_every > last_val // args.report_every
            if total >= args.steps or due:
                val_ckpt = args.out / f'checkpoint_{total:07}.pt'
                save_weights(model, val_ckpt)
                groups = evaluate(pool, validation, args.out, args.seed, val_ckpt, f'validation_{total:07}')
                score_96 = old.validation_score(groups)
                score_48 = subset_validation_score(groups, min(48, len(validation)))
                baseline = rp.exp.load(args.out / 'validation_0000000_routes.json')
                comparison = {}
                for count, rows in groups.items():
                    before = baseline[str(count)]
                    rp.prior.old.checked(rows, before)
                    paired = previous.summary(before, rows)
                    long_r = [r for r in rows if r['initial_route_mm'] >= 70.0]
                    comparison[count] = dict(
                        safe=paired['safe'], rescues=paired['rescues'], losses=paired['losses'],
                        long_routes=len(long_r),
                        long_wall_only=sum(
                            r['ending'] == 'collision' and r['wall_s'] > 0
                            and not r['particle_events'] and r['particle_s'] == 0
                            for r in long_r
                        ),
                    )
                rp.exp.save(args.out / f'paired_init_{total:07}.json', comparison)
                last_val = total
                if tuple(score_96) > tuple(best['score']):
                    best = dict(decisions=total, score=score_96, score_48=score_48, file=val_ckpt.name)
                    rp.exp.save(args.out / 'selection.json', best)
                print('Validation', total, 'val96=', score_96, 'val48=', score_48, flush=True)

            torch.save(dict(
                model=model.state_dict(),
                actor_opt=actor_opt.state_dict(),
                critic_opt=critic_opt.state_dict(),
                routes_rng=rng.bit_generator.state,
                gpu_rng=gpu_rng.get_state(),
                total=total, serial=serial, last_val=last_val, best=best,
            ), state_path.with_suffix('.tmp'))
            state_path.with_suffix('.tmp').replace(state_path)

        tested_at = best['decisions']
        weights = args.out / f'checkpoint_{tested_at:07}.pt'
        tested = dict(decisions=tested_at, file=weights.name, sha256=rp.cam.digest(weights))
        results = evaluate(pool, test, args.out, args.seed, weights, 'test')
        controls = old.archived_controls(args.archive, args.baseline, panel['test'], test)
        original = study.archived_ppo(args.original, test)
        study.report(args.out, 'test', controls, original, results)
        fresh_groups = evaluate(pool, fresh, args.out, args.seed, weights, 'fresh')
        rp.exp.save(
            args.out / 'fresh_summary.json',
            {c: previous.summary(rows, rows) for c, rows in fresh_groups.items()},
        )

    rp.exp.save(args.out / 'complete.json', dict(
        decisions=total, tested=tested, best_validation=best,
        test_routes=len(test), fresh_routes=len(fresh),
    ))


if __name__ == '__main__':
    main()
