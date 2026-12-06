"""Train a camera-only continuous PPO reference policy on moving-obstacle routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from marl.v3.waypoint_dqn import clearance_costs
from scripts.v3 import full_navigation_episode as nav
from scripts.v3 import train_dynamic_obstacle_avoidance as previous


rp = previous.rp
SEED = 23891
MAX_OFFSET_MM = 1.0
ARMS = ('base', 'rule', 'rl', 'ppo')
END_REWARD = {'success': 3., 'collision': -4., 'timeout': -2., 'lost': -4.5}


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(2, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(384 + previous.FEATURE_COUNT + 1, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 96), nn.SiLU(),
        )
        self.actor = nn.Linear(96, 3)
        self.critic = nn.Linear(96, 1)
        nn.init.orthogonal_(self.actor.weight, gain=.05)
        nn.init.zeros_(self.actor.bias)

    def forward(self, image, state):
        features = self.trunk(torch.cat((self.image(image.float()), state), dim=1))
        return self.actor(features), self.critic(features).squeeze(-1)


def observation(obs, masks):
    state = obs[:previous.FEATURE_COUNT].copy()
    distance = np.linalg.norm(state[:3])
    state[:3] /= max(distance, 1.e-6)
    state = np.r_[state.clip(-4., 4.), np.log1p(distance) / 4.].astype(np.float32)
    return masks[:, 1::3, 1::3].astype(np.uint8), state


def offset(vector):
    # Map the Gaussian latent action to the interior of the 1 mm action ball.
    return MAX_OFFSET_MM * vector * (1. + vector.square().sum(dim=-1, keepdim=True)).rsqrt()


@lru_cache(maxsize=2)
def frozen(path):
    policy = ActorCritic()
    policy.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return policy.eval()


def advantages(rewards, values, durations):
    discounts = .99 ** (durations / previous.PERIOD)
    discounts[-1] = 0.
    deltas = rewards + discounts * np.r_[values[1:], 0.] - values
    result = np.empty_like(values)
    tail = 0.
    for i in reversed(range(len(values))):
        tail = deltas[i] + discounts[i] * .95 ** (durations[i] / previous.PERIOD) * tail
        result[i] = tail
    return result


def rollout(job):
    case, split, count, mode, weights, serial, std = job
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, split)
    cluster = int(team[-1])
    identity = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                    start=row['starts'][cluster], target=row['targets'][cluster], flow=flow)
    rp.prior.old.checked([identity], [case])
    scene, _ = nav.scene_graph(json.dumps(row['task'], sort_keys=True))
    added, _ = previous.route_particles(scene, row, cluster)
    task = dict(row['task'], obstacles=count)
    challenge, _ = nav.scene_graph(json.dumps(task, sort_keys=True))
    selected = added[:, ::2] if count == 28 else added
    layout = np.concatenate((scene.particles, selected.reshape(-1, 3)))
    if len(layout) != count or not np.array_equal(scene.geometry, challenge.geometry):
        raise ValueError(f'Obstacle layout mismatch for route {index}')
    row = dict(row, task=task, base=challenge.base_task_hash, challenge_particles_mm=layout)

    teacher = previous.ResidualAvoidance('rule', None) if mode == 'demo' else None
    policy = frozen(weights) if weights is not None else None
    rng = np.random.default_rng([SEED, index, count, serial])
    images, states, actions, values, measurements = [], [], [], [], []
    time, geo, exposure = 0., float(row['length_mm'][cluster]), 0.
    decision_count, max_offset = 0, 0.

    def demo(obs, moves, masks, pos, goal):
        image, state = observation(obs, masks)
        reference = teacher.transform(obs, moves, masks, pos, goal)[0]
        images.append(image)
        states.append(state)
        actions.append(rp.cam.limited(reference, MAX_OFFSET_MM).astype(np.float32))
        return np.broadcast_to(reference, moves.shape)

    @torch.inference_mode()
    def reference(obs, masks, _pos, _goal):
        nonlocal decision_count, max_offset
        image, state = observation(obs, masks)
        mu, value = policy(torch.from_numpy(image[None]), torch.from_numpy(state[None]))
        latent = mu[0]
        if mode == 'sample':
            latent = latent + torch.from_numpy(rng.normal(0., std, 3).astype(np.float32))
            images.append(image)
            states.append(state)
            actions.append(latent.numpy())
            values.append(value.item())
            measurements.append((time, geo, exposure))
        move = offset(latent).numpy()
        decision_count += 1
        max_offset = max(max_offset, float(np.linalg.norm(move)))
        return move

    def physics(env, info, distances, _velocity):
        nonlocal time, geo, exposure
        time, geo = float(env.elapsed_s), float(distances[cluster])
        _, radius, radial, _ = env.transport.coordinates(
            env.positions_mm[:2], env.edges[:2], env.solution)
        wall, particle = clearance_costs(env, 2, radius - radial - env.body_radius[:2])[:, cluster]
        exposure += info['step_duration_s'] * (.45 * wall + .8 * particle)

    result, _, _ = nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + index,
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        reference_policy=reference if policy is not None else None,
        candidate_transform=demo if teacher is not None else None,
        on_physics=physics if mode == 'sample' else None,
    )
    ending = result['ending']
    if ending not in END_REWARD or result['safe'] != (ending == 'success'):
        raise ValueError(f'Unexpected simulation outcome on route {index}: {ending}')
    if policy is not None and decision_count != sum(result['action_counts'][cluster]):
        raise ValueError(f'Policy did not supply every reference on route {index}')
    record = dict(**case, ending=ending, actual_s=result['elapsed_s'], time_s=result['time_s'],
                  wall_s=result['wall_s'], particle_s=result['particle_s'],
                  particle_events=result['particle_events'], decisions=decision_count,
                  max_offset_mm=max_offset)
    if mode == 'eval':
        return record, None
    batch = dict(image=np.asarray(images), state=np.asarray(states), action=np.asarray(actions))
    if mode == 'sample':
        duration, distance, cost = np.diff(measurements + [(time, geo, exposure)], axis=0).T
        if np.any(duration <= 0.):
            raise ValueError(f'Invalid decision interval on route {index}')
        rewards = np.clip(-.28 * distance, -.75, .75) - .055 * duration - cost
        rewards[-1] += END_REWARD[ending]
        estimates = np.asarray(values, dtype=np.float32)
        advantage = advantages(rewards, estimates, duration)
        batch.update(advantage=advantage, returns=advantage + estimates)
        record['reward'] = float(rewards.sum())
    return record, batch


def collect(pool, cases, mode, weights, serial, std):
    jobs = [(case, 'train', previous.COUNTS[i % 2], mode, weights, serial, std)
            for i, case in enumerate(cases)]
    results = list(pool.map(rollout, jobs, chunksize=1))
    rows, batches = zip(*results)
    rp.prior.old.checked(rows, cases)
    batch = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
    return rows, batch


def optimize(policy, data, std, *, device):
    batch = {key: torch.from_numpy(value).to(device) for key, value in data.items()}
    images, states, actions = (batch[key] for key in ('image', 'state', 'action'))
    n = len(actions)
    ppo = 'advantage' in batch
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1.e-4 if ppo else 8.e-4)
    if ppo:
        with torch.no_grad():
            mu = torch.cat([policy(images[i:i + 512], states[i:i + 512])[0] for i in range(0, n, 512)])
            old_logprob = -.5 * ((actions - mu) / std).square().sum(dim=1)
            adv = batch['advantage']
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.e-6)

    for _ in range(4 if ppo else 10):
        for i in torch.randperm(n, device=device).split(256):
            mu, value = policy(images[i], states[i])
            if ppo:
                logprob = -.5 * ((actions[i] - mu) / std).square().sum(dim=1)
                ratio = (logprob - old_logprob[i]).clamp(-8., 8.).exp()
                objective = torch.minimum(ratio * adv[i], ratio.clamp(.85, 1.15) * adv[i])
                loss = -objective.mean() + .35 * F.smooth_l1_loss(value, batch['returns'][i])
            else:
                loss = F.mse_loss(offset(mu), actions[i])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .65)
            optimizer.step()


def run_training(pool, out, train, rounds, demonstrations, routes_per_round, device):
    for k in range(rounds + 1):
        path = out / f'policy_{k:02}.pt'
        stats_path = out / f'training_{k:02}.json'
        if path.exists() and stats_path.exists():
            continue
        torch.manual_seed(SEED + k)
        if k == 0:
            cases, mode, weights, std = train[:demonstrations], 'demo', None, 0.
            policy = ActorCritic().to(device)
        else:
            start = demonstrations + (k - 1) * routes_per_round
            cases, mode = train[start:start + routes_per_round], 'sample'
            weights = out / f'policy_{k - 1:02}.pt'
            policy = ActorCritic().to(device)
            policy.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
            std = .20 - .07 * (k - 1) / max(1, rounds - 1)
        print(f'Collecting {mode} round {k} on {len(cases)} routes', flush=True)
        rows, data = collect(pool, cases, mode, weights, k, std)
        optimize(policy, data, std, device=device)
        torch.save(policy.state_dict(), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        stats = dict(round=k, mode=mode, decisions=len(data['action']), routes=len(rows),
                     safe=sum(r['ending'] == 'success' for r in rows),
                     collisions=sum(r['ending'] == 'collision' for r in rows),
                     std=std, records=rows)
        if mode == 'sample':
            stats['mean_reward'] = float(np.mean([r['reward'] for r in rows]))
        rp.exp.save(stats_path, stats)
        print({key: value for key, value in stats.items() if key != 'records'}, flush=True)


def evaluate(pool, cases, out, tag, weights):
    results = {count: [] for count in previous.COUNTS}
    for start in range(0, len(cases), 72):
        subset = cases[start:start + 72]
        path = out / f'{tag}_{start:04}.json'
        if not path.exists():
            jobs = [(case, 'test', count, 'eval', weights, 0, 0.)
                    for case in subset for count in previous.COUNTS]
            rows = [r for r, _ in pool.map(rollout, jobs, chunksize=1)]
            rp.exp.save(path, {count: rows[i::len(previous.COUNTS)]
                               for i, count in enumerate(previous.COUNTS)})
        batch = rp.exp.load(path)
        for count, records in results.items():
            records.extend(rp.prior.old.checked(batch[str(count)], subset))
        print(f'{tag} {min(start + 72, len(cases))}/{len(cases)} routes at both counts', flush=True)
    return results


def validation_score(results):
    rows = [row for records in results.values() for row in records]
    return (sum(r['ending'] == 'success' for r in rows),
            -sum(r['ending'] == 'collision' for r in rows),
            -sum(r['time_s'] for r in rows))


def archived_controls(archive, baseline_csv, panel, test):
    base = previous.archive(baseline_csv, panel)
    controls = {}
    for count in previous.COUNTS:
        arms = {'base': base[count][:len(test)]}
        for arm in ('rule', 'rl'):
            rows = []
            for start in range(0, len(test), 96):
                rows.extend(rp.exp.load(archive / f'test_{count}_{arm}_{start:04}.json'))
            arms[arm] = rp.prior.old.checked(rows[:len(test)], test)
        controls[count] = arms
    return controls


def verify_controls(pool, controls):
    pairs = [(row, count) for count, arms in controls.items() for row in arms['base'][:4]]
    jobs = [({k: row[k] for k in rp.exp.ID}, 'test', count, 'base', None) for row, count in pairs]
    for (expected, count), (actual, _) in zip(
            pairs, pool.map(previous.rollout, jobs, chunksize=1), strict=True):
        if actual['ending'] != expected['ending'] or not np.allclose(
                [actual[k] for k in ('actual_s', 'wall_s', 'particle_s', 'particle_events')],
                [expected[k] for k in ('actual_s', 'wall_s', 'particle_s', 'particle_events')], atol=1.e-8):
            raise ValueError(f'Archived control differs on route {expected["index"]}, {count} particles')
    print('Reproduced archived baseline on eight route-density pairs', flush=True)


def report(out, controls, results):
    stats = {}
    fields = ('ending', 'actual_s', 'wall_s', 'particle_s', 'particle_events')
    with (out / 'test_paired_routes.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('obstacles', *rp.exp.ID, *(f'{arm}_{k}' for arm in ARMS for k in fields),
                         'ppo_decisions', 'ppo_max_offset_mm'))
        for count, ppo_rows in results.items():
            arms = dict(**controls[count], ppo=ppo_rows)
            stats[count] = {arm: previous.summary(arms['base'], rows) for arm, rows in arms.items()}
            for arm in ('rule', 'rl'):
                stats[count][f'ppo_vs_{arm}'] = previous.summary(arms[arm], ppo_rows)
            for group in zip(*(arms[arm] for arm in ARMS), strict=True):
                writer.writerow((count, *(group[0][k] for k in rp.exp.ID),
                                 *(row[k] for row in group for k in fields),
                                 group[-1]['decisions'], group[-1]['max_offset_mm']))
    rp.exp.save(out / 'test_summary.json', stats)
    print({count: {arm: (rows[arm]['safe'], rows[arm]['n'], rows[arm]['collision']) for arm in ARMS}
           for count, rows in stats.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('archive', type=Path, help='Prior three-arm output directory')
    parser.add_argument('baseline', type=Path, help='Prior dynamic-obstacle paired_routes.csv')
    parser.add_argument('--workers', type=int, default=18)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    panel = rp.exp.load(previous.PANEL)
    protocol = rp.exp.load(args.archive / 'protocol.json')
    if protocol['panel'] != rp.cam.digest(previous.PANEL) or protocol['baseline'] != rp.cam.digest(args.baseline):
        raise ValueError('The archived study used a different route panel or baseline')
    train_cases = {row['index']: row for row in panel['train']}
    val_cases = {row['index']: row for row in panel['validation']}
    train = [train_cases[i] for i in protocol['train_indices']]
    validation = [val_cases[i] for i in protocol['validation_indices']]
    test = panel['test']
    demo, per_round, rounds = (8, 8, 1) if args.smoke else (192, 96, 6)
    checkpoints = (0, 1) if args.smoke else (0, 3, 6)
    if args.smoke:
        validation, test = validation[:4], test[:4]
    rp.cam.fix_json(out / 'protocol.json', dict(
        seed=SEED, panel=protocol['panel'], baseline=protocol['baseline'],
        archive=rp.cam.digest(args.archive / 'test_paired_routes.csv'),
        script=rp.cam.digest(__file__), simulation=rp.cam.digest(nav.__file__),
        train_indices=[r['index'] for r in train[:demo + rounds * per_round]],
        validation_indices=[r['index'] for r in validation], test_routes=len(test),
        counts=previous.COUNTS, demo_routes=demo, routes_per_round=per_round, rounds=rounds,
        checkpoints=checkpoints, max_offset_mm=MAX_OFFSET_MM, period_s=previous.PERIOD,
        active_speed_mm_s=previous.SPEED, training_device=args.device,
        selection='trained PPO checkpoints ranked by validation safe arrivals, fewer collisions, lower scored time',
    ))
    controls = archived_controls(args.archive, args.baseline, panel['test'], test)
    selection = {}
    # Fork CPU simulation before optionally initializing CUDA on the training process.
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        verify_controls(pool, controls)
        run_training(pool, out, train, rounds, demo, per_round, args.device)
        for k in checkpoints:
            weights = out / f'policy_{k:02}.pt'
            rows = evaluate(pool, validation, out, f'validation_{k:02}', weights)
            selection[k] = validation_score(rows)
            print(f'Validation checkpoint {k}: {selection[k]}', flush=True)
        best = max(checkpoints[1:], key=selection.get)
        weights = out / f'policy_{best:02}.pt'
        rp.exp.save(out / 'selection.json', dict(chosen=best, scores=selection, sha256=rp.cam.digest(weights)))
        print(f'Selected checkpoint {best} before held-out evaluation', flush=True)
        results = evaluate(pool, test, out, 'test', weights)
    report(out, controls, results)


if __name__ == '__main__':
    main()
