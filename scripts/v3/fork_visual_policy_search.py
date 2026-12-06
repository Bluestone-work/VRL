"""Fit a reactive optical steering policy by episodic cross-entropy policy search."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import process_time_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marl.v3.direct_waypoint_q import _RAYS
from marl.v3.navigation_controls import visual_choice
from scripts.v3 import long_single_navigation as nav
from scripts.v3.train_fork_recovery import PIXELS, Recovery, map_gaps, normalized
from scripts.v3.visual_escape_navigation import route_info

OUT = nav.OUT / 'fork_visual_policy_search'
OLD = nav.OUT / 'fork_camera_recovery_mc'
NAMES = ('warning_gap', 'align', 'clearance', 'momentum', 'drift_compensation', 'stride', 'long_clearance')
INITIAL = np.array([.84, 1.45, 2., .2, .3, .65, 1.])
LOW = np.array([.18, .35, .1, -.1, 0., .36, 0.])
HIGH = np.array([1.42, 3., 5., 1.1, .85, 1.05, 4.])
SEEDS = (9041, 9042)
GENERATIONS = 3
POPULATION = 9
FRACTIONS = np.array([.25, .5, .75, 1.])
ID = ('index', 'scene_seed', 'anatomy', 'start', 'target', 'flow')


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text())


def route_key(row):
    return row['anatomy'], int(row['start']), int(row['target'])


class Steering:
    def __init__(self, params):
        (self.warning, self.align, self.clearance, self.momentum,
         self.compensation, self.stride, self.far) = params
        self.drift = np.zeros(3)
        self.interventions = 0

    def transform(self, obs, moves, masks, pos, goal):
        distance = np.linalg.norm(obs[:3])
        if not obs[9:12].all():
            return moves
        velocity = obs[3:6]
        self.drift = .75 * self.drift + .25 * np.clip(velocity - 1.5 * obs[6:9], -.6, .6)
        if distance < .42:
            return moves
        goal_direction = obs[:3] / distance
        vision = map_gaps(masks)
        nominal = moves[visual_choice(obs, moves)]
        probe = FRACTIONS[:, None] * (nominal + .5 * self.drift)
        x, y, z = np.rint(13 + probe.T / .12).astype(int).clip(0, 26)
        available = min(vision[0][y, x].min(), vision[1][z, x].min())
        if available >= self.warning and velocity @ goal_direction >= .15:
            return moves
        # Clearances and visible obstructions are evaluated in the two camera projections.
        gap = np.minimum(vision[0][PIXELS[:, :, 1], PIXELS[:, :, 0]],
                         vision[1][PIXELS[:, :, 2], PIXELS[:, :, 0]])
        patent = np.logical_and.accumulate(gap >= .12, axis=1).mean(axis=1)
        near = np.minimum(gap[:, :3], .72).mean(axis=1)
        far = np.minimum(gap[:, 3:], .72).mean(axis=1)
        score = (1.3 * patent + self.align * (_RAYS @ goal_direction)
                 + self.clearance * near + self.far * far + self.momentum * (_RAYS @ normalized(velocity)))
        step = min(self.stride, distance)
        for det in obs[21:56].reshape(-1, 7):
            if det[0]:
                rel = step * _RAYS - .5 * (velocity + det[4:])
                fraction = np.clip((rel @ det[1:4]) / np.maximum((rel ** 2).sum(1), 1.e-8), 0., 1.)
                sep = np.linalg.norm(det[1:4] - fraction[:, None] * rel, axis=1)
                score -= 5. * np.maximum(.35 - sep, 0.)
        self.interventions += 1
        return np.broadcast_to(step * _RAYS[score.argmax()] - self.compensation * self.drift, moves.shape)


def episode(job, *, flow_override=None):
    index, split, kind, weights = job
    row, team, flow = nav.random_route(index, split)
    if flow_override is not None:
        flow = flow_override
    if kind == 'search':
        policy = Steering(weights)
    elif kind == 'rule':
        policy = None
    else:
        policy = Recovery(kind, 0. if weights is None else weights)
    started = 0
    cpu_ns = 0
    decisions = 0

    def transform(obs, moves, masks, pos, goal):
        nonlocal started
        started = process_time_ns()
        return policy.transform(obs, moves, masks, pos, goal) if policy else moves

    def decided(*_):
        nonlocal cpu_ns, decisions
        cpu_ns += process_time_ns() - started
        decisions += 1

    result, _, _ = nav.episode(row, flow, team, 'rule', 12, None, nav.SEED + index,
                               first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.5,
                               candidate_transform=transform, on_decision=decided)
    i = int(team[-1])
    assert result['safe'] == (result['ending'] == 'success')
    return dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                start=row['starts'][i], target=row['targets'][i], flow=flow, ending=result['ending'],
                time_s=result['time_s'], actual_s=result['elapsed_s'], decisions=decisions,
                cpu_ms=cpu_ns / 1.e6, changes=policy.interventions if policy else 0)


def metrics(base, rows):
    if len(base) != len(rows) or any(any(a[k] != b[k] for k in ID) for a, b in zip(base, rows)):
        raise ValueError('Unmatched route pairs')
    before = np.array([r['ending'] == 'success' for r in base])
    after = np.array([r['ending'] == 'success' for r in rows])
    wins = int(sum(after & ~before))
    losses = int(sum(before & ~after))
    return dict(safe=int(after.sum()), rescues=wins, losses=losses, score=wins - 1.5 * losses,
                collision=sum(r['ending'] == 'collision' for r in rows),
                timeout=sum(r['ending'] == 'timeout' for r in rows),
                lost=sum(r['ending'] == 'lost' for r in rows),
                mean_scored_s=float(np.mean([r['time_s'] for r in rows])))


def ranking(m):
    return (m['score'], -m['losses'], -m['mean_scored_s'])


def make_panel(pool):
    path = OUT / 'panels.json'
    if path.exists():
        return load(path)
    prior = nav.OUT / 'overnight_interventions_camera_risk_strict' / 'panels.json'
    validation = load(prior)['validation']
    used, seeds = set(), set()

    def exclude(rows):
        for r in rows:
            used.add(route_key(r))
            seeds.add(int(r['scene_seed']))

    for p in sorted(nav.OUT.rglob('panels.json')):
        panels = load(p)
        for rows in panels.values():
            if isinstance(rows, list) and rows and isinstance(rows[0], dict) and all(k in rows[0] for k in ID[1:5]):
                exclude(rows)
    exclude(load(nav.OUT / 'flow_observations/new_routes.json'))
    exclude(load(nav.OUT / 'dqn_plateau/additional_panel.json'))
    exclude(load(nav.OUT / 'dqn_10000/confirm_panel.json'))
    with (nav.OUT / 'test_manifest.csv').open() as stream:
        exclude(csv.DictReader(stream))
    confirm = []
    index = 1846000
    while len(confirm) < 768:
        for row in pool.map(route_info, range(index, index + 192), chunksize=4):
            if route_key(row) not in used and row['scene_seed'] not in seeds:
                exclude([row])
                confirm.append(row)
                if len(confirm) == 768:
                    break
        index += 192
    panel = dict(validation=validation, confirm=confirm)
    save(path, panel)
    return panel


def collect(pool, panel, split, kind, params, path):
    if path.exists():
        rows = load(path)
    else:
        jobs = [(r['index'], split, kind, params) for r in panel]
        rows = list(pool.map(episode, jobs, chunksize=1))
        save(path, rows)
    if len(rows) != len(panel) or any(any(r[k] != p[k] for k in ID) for r, p in zip(rows, panel)):
        raise ValueError(f'Panel mismatch at {path}')
    return rows


def training(pool):
    baseline = [json.loads(s) for s in (OLD / 'train_rule.jsonl').read_text().splitlines()]
    candidates = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        mean = INITIAL.copy()
        spread = .32 * (HIGH - LOW)
        for generation in range(GENERATIONS):
            panel = [baseline[i] for i in rng.choice(len(baseline), size=36, replace=False)]
            samples = np.clip(rng.normal(mean, spread, (POPULATION, len(mean))), LOW, HIGH)
            samples[0] = mean
            ranked = []
            for j, params in enumerate(samples):
                name = f's{seed}_g{generation}_p{j}'
                rows = collect(pool, panel, 'train', 'search', params, OUT / 'train' / f'{name}.json')
                ranked.append(dict(name=name, seed=seed, generation=generation, weights=params.tolist(),
                                   metrics=metrics(panel, rows)))
            ranked.sort(key=lambda c: ranking(c['metrics']), reverse=True)
            elite = np.array([c['weights'] for c in ranked[:3]])
            mean = .2 * mean + .8 * elite.mean(axis=0)
            spread = np.maximum(.08 * (HIGH - LOW), .25 * spread + .75 * elite.std(axis=0))
            candidates.append(ranked[0])
            save(OUT / 'train' / f's{seed}_g{generation}_scores.json', ranked)
            print('train', seed, generation, ranked[0]['metrics'], flush=True)
    return candidates


def evaluate(pool, panel, stage, name, kind, params=None):
    return collect(pool, panel, 'test', kind, params, OUT / stage / f'{name}.json')


def select(pool, candidates, panel):
    base = evaluate(pool, panel, 'validation', 'rule', 'rule')

    def score(name, mode, weights):
        rows = evaluate(pool, panel, 'validation', name, mode, weights)
        return dict(name=name, mode=mode, weights=weights, metrics=metrics(base, rows))
    learned = [score(c['name'], 'search', c['weights']) for c in candidates]
    controls = [score(k, k, None) for k in ('on', 'wide', 'early')]
    controls.append(score('initial', 'search', INITIAL.tolist()))
    lock = dict(learned=max(learned, key=lambda c: ranking(c['metrics'])),
                fixed=max(controls, key=lambda c: ranking(c['metrics'])),
                candidates=learned + controls,
                panel_sha256=hashlib.sha256((OUT / 'panels.json').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(OUT / 'selection.json', lock)
    return lock


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    for name in ('train', 'validation', 'confirm'):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        panel = make_panel(pool)
        training_rows = [json.loads(s) for s in (OLD / 'train_rule.jsonl').read_text().splitlines()]
        val, test = panel['validation'], panel['confirm']
        if (len({route_key(r) for r in val + test}) != len(val) + len(test)
                or {route_key(r) for r in training_rows} & {route_key(r) for r in val + test}):
            raise ValueError('Route identities overlap across training, validation or confirmation')
        protocol = dict(method='Episodic cross-entropy policy search', parameter_order=NAMES,
                        initial=INITIAL.tolist(), lower=LOW.tolist(), upper=HIGH.tolist(),
                        seeds=SEEDS, generations=GENERATIONS, candidates_per_generation=POPULATION,
                        episodes_per_candidate=36, training_pool=len(training_rows),
                        ranking='rescues minus 1.5 losses; ties prefer fewer losses then shorter mean scored time',
                        controls=['rule', 'on', 'wide', 'early', 'initial'],
                        primary='Validation-selected policy versus rule and strongest validation-selected fixed control',
                        ancillary='Other search seed; initial weights; fixed early recovery; same-route weak vs jump flow',
                        panel_sha256=hashlib.sha256((OUT / 'panels.json').read_bytes()).hexdigest(),
                        train_rule_sha256=hashlib.sha256((OLD / 'train_rule.jsonl').read_bytes()).hexdigest(),
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        protocol_file = OUT / 'protocol.json'
        if protocol_file.exists() and load(protocol_file) != json.loads(json.dumps(protocol)):
            raise ValueError('Run configuration differs from the cached simulations')
        save(protocol_file, protocol)
        lock_path = OUT / 'selection.json'
        lock = load(lock_path) if lock_path.exists() else select(pool, training(pool), panel['validation'])
        if (lock['panel_sha256'] != hashlib.sha256((OUT / 'panels.json').read_bytes()).hexdigest()
                or lock['script_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            raise ValueError('The frozen evaluation protocol changed')
        print('frozen', lock['learned']['name'], lock['fixed']['name'], flush=True)
        evaluate(pool, panel['confirm'], 'confirm', 'rule', 'rule')
        for label in ('fixed', 'learned'):
            arm = lock[label]
            evaluate(pool, panel['confirm'], 'confirm', label, arm['mode'], arm['weights'])
        other_seed = max((c for c in lock['candidates'] if c['name'].startswith('s')
                          and c['name'].split('_')[0] != lock['learned']['name'].split('_')[0]),
                         key=lambda c: ranking(c['metrics']))
        evaluate(pool, panel['confirm'], 'confirm', 'other_seed', 'search', other_seed['weights'])
        if lock['fixed']['name'] != 'initial':
            evaluate(pool, panel['confirm'], 'confirm', 'initial', 'search', INITIAL.tolist())
        if lock['fixed']['name'] != 'early':
            evaluate(pool, panel['confirm'], 'confirm', 'early', 'early')
        print('complete', len(panel['confirm']), flush=True)


if __name__ == '__main__':
    main()
