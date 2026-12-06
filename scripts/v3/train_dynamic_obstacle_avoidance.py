"""Train and evaluate a camera-only residual Double DQN for moving obstacles."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from marl.v3.candidate_q import DESCRIPTORS, describe_moves
from marl.v3.local_camera import FEATURE_COUNT, SLOTS
from scripts.v3.evaluate_dynamic_obstacle_density import PANEL, rp, route_particles, scene_graph, summary


COUNTS = (28, 48)
ARMS = ('base', 'rule', 'rl')
SEED = 42179
RISK_GATE_MM = .40
ANGLES = np.arange(8) * np.pi / 4
N_ACTIONS = 3 + len(ANGLES)
ACTION_LABELS = ['continue', 'slow', 'hold', *[f'offset_{i}' for i in range(len(ANGLES))]]
SPEED = 1.50
PERIOD = .5


def candidates(reference, obs):
    norm = np.linalg.norm(reference)
    axis = reference / norm
    normal = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    normal /= np.linalg.norm(normal)
    other = np.cross(axis, normal)
    lateral = np.cos(ANGLES)[:, None] * normal + np.sin(ANGLES)[:, None] * other
    offsets = .65 * reference + .26 * lateral
    moves = np.vstack([reference, .5 * reference, np.zeros(3), offsets])
    return moves, describe_moves(obs, moves, SPEED, PERIOD, .08)


def rule_action(descriptors):
    progress, wall, particle, lateral = descriptors[:, 3:7].T
    score = progress - 3.0 * np.maximum(.12 - wall, 0)
    score -= 4.0 * np.maximum(.31 - particle, 0) + .05 * lateral
    return int(score.argmax())


class AvoidanceQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(FEATURE_COUNT, 64), nn.LayerNorm(64), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(64 + DESCRIPTORS, 64), nn.SiLU(),
                                   nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, visual, moves):
        context = self.context(visual.clamp(-4, 4))
        context = context[:, None].expand(-1, moves.shape[1], -1)
        return self.score(torch.cat((context, moves), dim=-1)).squeeze(-1)


@lru_cache(maxsize=4)
def frozen(path):
    model = AvoidanceQ()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


class ResidualAvoidance:
    def __init__(self, arm, rng, model=None):
        self.base = rp.CameraController(lambda _: 1)
        self.arm = arm
        self.rng = rng
        self.model = model
        self.choices = np.zeros(N_ACTIONS, dtype=int)
        self.visual = []
        self.moves = []
        self.taken = []
        self.measurements = []
        self.geo = 0.
        self.time = 0.
        self.last_gate = None
        self.last_seen = None

    @torch.inference_mode()
    def transform(self, obs, moves, masks, pos, goal):
        original = self.base.transform(obs, moves, masks, pos, goal)
        ref = original[0]
        visible = obs[21:FEATURE_COUNT].reshape(SLOTS, 7)
        if np.any(visible[:, 0]):
            self.last_seen = self.time
        if np.linalg.norm(ref) < 1.e-8 or not np.any(visible[:, 0]):
            return original
        options, descriptors = candidates(ref, obs)
        if descriptors[0, 5] >= RISK_GATE_MM:
            return original
        self.last_gate = self.time
        visual = obs[:FEATURE_COUNT]
        action = 0
        if self.arm == 'rule':
            action = rule_action(descriptors)
        elif self.arm == 'rl':
            values = self.model(torch.from_numpy(visual[None]), torch.from_numpy(descriptors[None]))
            action = int(values.argmax())
        elif self.arm == 'explore':
            mode = self.rng.random()
            action = (rule_action(descriptors) if mode < .35 else 0 if mode < .60
                      else int(self.rng.integers(N_ACTIONS)))
            self.visual.append(visual.copy())
            self.moves.append(descriptors)
            self.taken.append(action)
            self.measurements.append((self.geo, self.time))
        self.choices[action] += 1
        return original if action == 0 else np.broadcast_to(options[action], moves.shape)

    def replay(self, ending, particle_contact):
        if not self.taken:
            return None
        time = np.array(self.measurements + [(self.geo, self.time)])
        geo_delta, seconds = np.diff(time, axis=0).T
        assert np.all(seconds > 0)
        gamma = .97 ** (seconds / PERIOD)
        reward = np.clip(-.12 * geo_delta - .035 * seconds, -1., 1.)
        terminal = {'success': 3., 'collision': -4. if particle_contact else -4.5,
                    'timeout': -2., 'lost': -4.5}
        reward[-1] += terminal[ending]
        gamma[-1] = 0.
        n = len(reward)
        n_step_return, n_step_discount = np.zeros(n), np.ones(n)
        for step in range(3):
            ix = np.minimum(np.arange(n) + step, n-1)
            n_step_return += n_step_discount * reward[ix]
            n_step_discount *= gamma[ix]
        next_ix = np.minimum(np.arange(n) + 3, n-1)
        visual = np.asarray(self.visual)
        moves = np.asarray(self.moves)
        return dict(obs=visual, moves=moves, action=np.asarray(self.taken), next_obs=visual[next_ix],
                    next_moves=moves[next_ix], reward=n_step_return.astype(np.float32),
                    discount=n_step_discount.astype(np.float32))


def rollout(job):
    case, split, count, arm, model_path = job
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, split)
    cluster = int(team[-1])
    identity = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                    start=row['starts'][cluster], target=row['targets'][cluster], flow=flow)
    rp.prior.old.checked([identity], [case])
    base, _ = scene_graph(json.dumps(row['task'], sort_keys=True))
    added, _ = route_particles(base, row, cluster)
    task = dict(row['task'], obstacles=count)
    challenge, _ = scene_graph(json.dumps(task, sort_keys=True))
    selected = added[:, ::2] if count == 28 else added
    layout = np.concatenate((base.particles, selected.reshape(-1, 3)))
    assert len(layout) == count and np.array_equal(base.geometry, challenge.geometry)
    row = dict(row, task=task, base=challenge.base_task_hash, challenge_particles_mm=layout)
    rng = np.random.default_rng([SEED, index, count])
    policy = ResidualAvoidance(arm, rng, frozen(model_path) if model_path else None)
    policy.geo = row['length_mm'][cluster]

    def physics(env, info, geo, velocity):
        policy.time, policy.geo = float(env.elapsed_s), float(geo[cluster])

    r, _, _ = rp.exp.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + index, first_contact_ends=True,
        image_guidance='forks', active_speed_mm_s=SPEED, candidate_transform=policy.transform,
        on_physics=physics)
    ending = r['ending']
    assert r['safe'] == (ending == 'success') and ending in ('success', 'collision', 'timeout', 'lost')
    particle = r['particle_s'] > 0 or r['particle_events'] > 0
    rec = dict(**case, ending=ending, actual_s=r['elapsed_s'], time_s=r['time_s'],
               wall_s=r['wall_s'], particle_s=r['particle_s'], particle_events=r['particle_events'],
               action_counts=policy.choices.tolist(), last_seen_s=policy.last_seen, last_gate_s=policy.last_gate)
    return rec, policy.replay(ending, particle) if arm == 'explore' else None


def fit(files, destination, updates):
    if destination.exists():
        return
    torch.manual_seed(SEED)
    arrays = [np.load(file) for file in files]
    try:
        replay = {key: torch.from_numpy(np.concatenate([chunk[key] for chunk in arrays]))
                  for key in arrays[0].files}
    finally:
        for chunk in arrays:
            chunk.close()
    model, target = AvoidanceQ(), AvoidanceQ()
    target.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=.0006)
    priorities = 1. + (replay['discount'] == 0).float() * 2.
    batch_rng = np.random.default_rng(SEED)
    n = len(replay['action'])
    weights = priorities.numpy() / float(priorities.sum())
    print(f'Fitting Double DQN on {n} camera risk decisions', flush=True)
    for step in range(updates):
        ix = batch_rng.choice(n, 192, p=weights)
        obs, moves = replay['obs'][ix], replay['moves'][ix]
        actions = replay['action'][ix, None]
        next_obs, next_moves = replay['next_obs'][ix], replay['next_moves'][ix]
        scores = model(obs, moves)
        chosen = scores.gather(1, actions).squeeze(1)
        with torch.no_grad():
            greedy = model(next_obs, next_moves).argmax(1, keepdim=True)
            future = target(next_obs, next_moves).gather(1, greedy).squeeze(1)
            expected = replay['reward'][ix] + replay['discount'][ix] * future
        loss = F.smooth_l1_loss(chosen, expected) + .06 * (scores.logsumexp(1) - chosen).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if (step + 1) % 80 == 0:
            target.load_state_dict(model.state_dict())
    torch.save(model.state_dict(), destination.with_suffix('.tmp'))
    destination.with_suffix('.tmp').replace(destination)


def collect(pool, cases, out):
    for start in range(0, len(cases), 64):
        dest = out / f'replay_{start:04d}.npz'
        if not dest.exists():
            jobs = [(case, 'train', COUNTS[i % 2], 'explore', None)
                    for i, case in enumerate(cases[start:start+64], start)]
            runs = list(pool.map(rollout, jobs, chunksize=1))
            replays = [replay for _, replay in runs if replay is not None]
            if not replays:
                raise ValueError('Training batch has no visual risk events')
            with dest.with_suffix('.tmp').open('wb') as file:
                np.savez_compressed(file, **{k: np.concatenate([d[k] for d in replays]) for k in replays[0]})
            dest.with_suffix('.tmp').replace(dest)
        print(f'Training rollouts {min(start+64,len(cases))}/{len(cases)}', flush=True)
        yield dest


def archive(path, cases):
    with path.open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if [int(row['index']) for row in rows] != [case['index'] for case in cases]:
        raise ValueError('Baseline CSV does not contain the original ordered test panel')
    outcome_types = {'ending': str, 'actual_s': float, 'time_s': float, 'wall_s': float,
                     'particle_s': float, 'particle_events': int}
    return {count: [dict(**case, **{k: fn(row[f'{k}_{count}']) for k, fn in outcome_types.items()})
                    for row, case in zip(rows, cases, strict=True)] for count in COUNTS}


def evaluate(pool, cases, out, model, name, baselines=None):
    results = {}
    for count in COUNTS:
        records = {} if baselines is None else {'base': baselines[count]}
        for arm in ARMS:
            if arm in records:
                continue
            batches = []
            for start in range(0, len(cases), 96):
                path = out / f'{name}_{count}_{arm}_{start:04d}.json'
                subset = cases[start:start+96]
                if not path.exists():
                    jobs = [(c, 'test', count, arm, model if arm == 'rl' else None) for c in subset]
                    rows = [rec for rec, _ in pool.map(rollout, jobs, chunksize=1)]
                    rp.exp.save(path, rp.prior.old.checked(rows, subset))
                batches.extend(rp.prior.old.checked(rp.exp.load(path), subset))
                print(f'{name} {count} {arm} {len(batches)}/{len(cases)}', flush=True)
            records[arm] = batches
        results[count] = records
    return results


def report(out, tag, results):
    stats = {}
    for count, arms in results.items():
        metrics = {arm: summary(arms['base'], runs) for arm, runs in arms.items()}
        metrics['rl_vs_rule'] = summary(arms['rule'], arms['rl'])
        for arm in ('rule', 'rl'):
            runs = arms[arm]
            metrics[arm]['actions'] = dict(zip(ACTION_LABELS, np.sum([r['action_counts'] for r in runs], axis=0).tolist()))
            metrics[arm]['altered_routes'] = sum(sum(r['action_counts'][1:]) > 0 for r in runs)
            particle_hits = [r for r in runs if r['particle_s'] > 0 or r['particle_events'] > 0]
            metrics[arm]['particle_hits_with_recent_gate'] = sum(
                r['last_gate_s'] is not None and r['actual_s'] - r['last_gate_s'] < 1. for r in particle_hits)
        stats[count] = metrics
    rp.exp.save(out / f'{tag}_summary.json', stats)
    fields = ('ending', 'actual_s', 'wall_s', 'particle_s', 'particle_events')
    with (out / f'{tag}_paired_routes.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(('obstacles', *rp.exp.ID, *(f'{arm}_{f}' for arm in ARMS for f in fields)))
        for count, arms in results.items():
            for group in zip(*(arms[k] for k in ARMS), strict=True):
                writer.writerow((count, *(group[0][k] for k in rp.exp.ID), *(r[f] for r in group for f in fields)))
    table = {count: {arm: (m['safe'], m['n'], round(m['pp'], 2), m['collision'])
                     for arm, m in metrics.items()} for count, metrics in stats.items()}
    print(tag, table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--workers', type=int, default=19)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    rp.cam.single_thread()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = rp.exp.load(PANEL)
    rng = np.random.default_rng(SEED)
    train_len, valid_len, test_len, updates = (18, 5, 5, 60) if args.smoke else (768, 96, 768, 1600)
    train = [panel['train'][i] for i in rng.permutation(len(panel['train']))[:train_len]]
    validation = [panel['validation'][i] for i in rng.permutation(len(panel['validation']))[:valid_len]]
    testing = panel['test'][:test_len]
    for key in (lambda r: r['index'], lambda r: r['scene_seed'],
                lambda r: (r['anatomy'], r['start'], r['target'])):
        a, b, c = [{key(r) for r in part} for part in (train, validation, testing)]
        assert not (a & b or a & c or b & c)
    rp.cam.fix_json(args.out / 'protocol.json', dict(seed=SEED, script=rp.cam.digest(__file__),
        panel=rp.cam.digest(PANEL), baseline=rp.cam.digest(args.baseline), counts=COUNTS,
        route_layout=rp.cam.digest(Path(__file__).with_name('evaluate_dynamic_obstacle_density.py')),
        original_models={p.name:rp.cam.digest(p) for p in (rp.sim.PASSAGE, rp.sim.PARENT, rp.PPO, rp.QR)},
        actions=ACTION_LABELS, gate_mm=RISK_GATE_MM, train_indices=[r['index'] for r in train],
        validation_indices=[r['index'] for r in validation], test_routes=len(testing), updates=updates,
        policy='Camera features only. At predicted particle gap below the gate, add residual options '
               'for proceeding, slowing, holding or lateral avoidance to the frozen equal blend. '
               'Rule baseline uses the same options and gate. One model shared across obstacle counts. '
               'Train on exploratory rollouts using three-event Double DQN, collision penalties and '
               'geodesic progress as training reward. Evaluate the frozen model on held-out routes.'))
    baseline = archive(args.baseline, panel['test'])
    model = args.out / 'avoidance_q.pt'
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        fit(list(collect(pool, train, args.out)), model, updates)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        valid = evaluate(pool, validation, args.out, model, 'validation')
        report(args.out, 'validation', valid)
        test = evaluate(pool, testing, args.out, model, 'test',
                        {count: rows[:test_len] for count, rows in baseline.items()})
        report(args.out, 'test', test)


if __name__ == '__main__':
    main()
