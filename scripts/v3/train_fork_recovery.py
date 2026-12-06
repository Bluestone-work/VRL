"""Paired Monte Carlo control of a visual recovery option on sparse-fork routes.

At the first camera-detected warning, the policy commits to keeping the
rule or enabling optical recovery at a learned choice of clearance thresholds.
Training fits option values with paired full-episode returns. Validation
selects a model and acceptance threshold. Confirmation runs the frozen
policy end to end.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marl.v3.direct_waypoint_q import _RAYS
from marl.v3.navigation_controls import visual_choice
from scripts.v3 import long_single_navigation as nav

OUT = nav.OUT / 'fork_camera_recovery_mc'
# Two projected silhouettes are pooled to 27x27 pixels at 0.12 mm/pixel.
RANGES = np.array([.24, .48, .72, .96, 1.2])
PIXELS = np.rint(13 + _RAYS[:, None, :] * RANGES[None, :, None] / .12).astype(int)


def normalized(v):
    return v / max(np.linalg.norm(v), 1.e-8)


def map_gaps(masks):
    pooled = masks.reshape(2, 27, 3, 27, 3).mean(axis=(2, 4)) > .5
    return [distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * .12 for m in pooled]


@lru_cache(maxsize=3)
def gate_model(mode='fitted'):
    filename = {'fitted': 'gate.npz', 'multi': 'gate_multi.npz', 'early_multi': 'gate_early.npz'}[mode]
    return dict(np.load(OUT / filename))


def estimate_gain(feature, model):
    delta = (model['x'] - feature) / model['scale']
    distance = np.minimum(delta ** 2, 6.).mean(axis=1)
    nearest = distance.argsort()[:15]
    weights = 1. / (.25 + distance[nearest])
    return np.average(model['delta'][nearest], weights=weights, axis=0)


class Recovery:
    def __init__(self, mode, threshold):
        self.mode = mode
        self.threshold = threshold
        self.feature = None
        self.accepted = False
        self.trigger = {'wide': .48, 'multi': .48, 'early': .84, 'early_multi': .84}.get(mode, .24)
        self.cutoff = self.trigger
        self.interventions = 0
        self.drift = np.zeros(3)
        self.goal = None
        self.previous = None
        self.rate = 0.
        self.evidence = None

    def transform(self, obs, moves, masks, pos, goal):
        action = visual_choice(obs, moves)
        goal_direction = normalized(obs[:3])
        dist = np.linalg.norm(obs[:3])
        velocity = obs[3:6]
        measured = bool(obs[9:12].all())
        if self.goal is None or np.linalg.norm(self.goal - goal) > .01:
            self.previous = None
            self.rate = 1.
        if measured:
            self.drift = .75 * self.drift + .25 * np.clip(velocity - 1.5 * obs[6:9], -.6, .6)
            if self.previous is not None:
                self.rate = .6 * self.rate + .4 * (self.previous - dist) / .5
            self.previous = dist
        self.goal = goal.copy()
        if dist < .42 or not measured:
            return moves
        maps = map_gaps(masks)
        # Worst-case projected lumen clearance along near-future paths.
        gap = np.minimum(maps[0][PIXELS[:, :, 1], PIXELS[:, :, 0]],
                         maps[1][PIXELS[:, :, 2], PIXELS[:, :, 0]])
        rule_move = moves[action]
        trajectory = rule_move[None, :] * np.linspace(.25, 1., 4)[:, None]
        trajectory += np.linspace(.125, .5, 4)[:, None] * self.drift
        ri = np.rint(13 + trajectory / .12).astype(int).clip(0, 26)
        rule_gap = min(maps[0][ri[:, 1], ri[:, 0]].min(), maps[1][ri[:, 2], ri[:, 0]].min())
        if rule_gap >= self.trigger and self.rate >= .15:
            return moves
        if self.feature is None:
            rays = obs[13:21].reshape(2, 4)
            self.feature = np.r_[np.log1p(dist), self.rate, rule_gap,
                np.dot(velocity, goal_direction), np.linalg.norm(velocity),
                np.dot(self.drift, goal_direction), np.linalg.norm(self.drift),
                rays.min(1), rays.max(1), rays.mean(1), gap.min(1).max(),
                np.linalg.norm(rule_move), np.abs(goal_direction)].astype(float)
            self.evidence = estimate_gain(self.feature, gate_model()) if self.mode == 'fitted' else None
            self.accepted = self.mode in ('on','wide','early') or (self.mode == 'fitted' and self.evidence > self.threshold)
            if self.mode in ('multi', 'early_multi'):
                values = estimate_gain(self.feature,gate_model(self.mode))
                self.accepted = max(values) > self.threshold
                self.cutoff = (.24, .48, .84)[int(values.argmax())]
                self.evidence = values.tolist()
        if not self.accepted or (rule_gap >= self.cutoff and self.rate >= .15):
            return moves
        length = min(.65, dist)
        # Favour patent paths in both camera views that point towards the
        # annotated junction. Penalize predicted particle encounters.
        align = _RAYS @ goal_direction
        usable = np.logical_and.accumulate(gap >= .12, axis=1).mean(axis=1)
        preferred = (1.3 * usable + 1.55 * align
                     + 1.9 * np.minimum(.55, gap).mean(axis=1)
                     + .25 * (_RAYS @ normalized(velocity)))
        for det in obs[21:56].reshape(-1, 7):
            if det[0]:
                relative = length * _RAYS - .5 * (velocity + det[4:])
                frac = np.clip((relative @ det[1:4]) / np.maximum((relative**2).sum(1), 1.e-8), 0., 1.)
                separation = np.linalg.norm(det[1:4] - frac[:, None]*relative, axis=1)
                preferred -= 5. * np.maximum(.35 - separation, 0.)
        direction = _RAYS[preferred.argmax()]
        offset = length * direction - .32 * self.drift
        result = moves.copy()
        # Only the recovered reference is requested by the local rule. Keep
        # the same five-tick actuator, rate and norm bounds as the baseline.
        result[:] = offset
        self.interventions += 1
        return result


def replay(job):
    index, split, mode, threshold = job
    row, team, flow = nav.random_route(index, split)
    ctl = Recovery(mode, threshold)
    result, _, _ = nav.episode(row, flow, team, 'rule', 12, None, nav.SEED+index, first_contact_ends=True,
                               image_guidance='forks', active_speed_mm_s=1.5, candidate_transform=ctl.transform)
    i = int(team[-1])
    return dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                start=row['starts'][i], target=row['targets'][i], flow=flow, ending=result['ending'],
                time_s=result['time_s'], feature=None if ctl.feature is None else ctl.feature.tolist(),
                changes=ctl.interventions, estimate=ctl.evidence)


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def collect(pool, panel, split, mode, threshold, path):
    seen = {r['index'] for r in read_rows(path)}
    ids = [r['index'] for r in panel if r['index'] not in seen]
    with path.open('a', buffering=1) as stream:
        for row in pool.map(replay, [(i, split, mode, threshold) for i in ids], chunksize=1):
            stream.write(json.dumps(row) + '\n')
    rows = read_rows(path)
    by_index = {r['index']:r for r in rows}
    for case in panel:
        assert all(by_index[case['index']][k] == v for k,v in case.items() if k in ('scene_seed','anatomy','start','target','flow'))
    return [by_index[r['index']] for r in panel]


def gain(off, on):
    return float(on['ending'] == 'success') - float(off['ending'] == 'success')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=('train','train_multi','train_early','validation','check_validation','confirm'), required=True)
    ap.add_argument('--panel', type=Path)
    ap.add_argument('--assessment-directory', type=Path, default=OUT)
    ap.add_argument('--train-start',type=int,default=731000)
    ap.add_argument('--train-count',type=int,default=256)
    ap.add_argument('--workers',type=int,default=5)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.phase.startswith('train'):
        panel = [dict(index=i) for i in range(args.train_start, args.train_start+args.train_count)]
    else:
        raw = json.loads(args.panel.read_text())
        panel_key = 'validation' if args.phase == 'check_validation' else args.phase
        panel = raw[panel_key] if isinstance(raw, dict) else raw
        assessment = args.assessment_directory
        assessment.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.phase == 'train':
            off = collect(pool,panel,'train','off',0,OUT/'train_rule.jsonl')
            use = [c for c,r in zip(panel,off) if r['feature'] is not None]
            on = collect(pool,use,'train','on',0,OUT/'train_recovery.jsonl')
            base = {r['index']:r for r in off}
            x = np.array([r['feature'] for r in on])
            y = np.array([gain(base[r['index']],r) for r in on])
            for r in on:
                assert np.allclose(base[r['index']]['feature'],r['feature'])
            np.savez(OUT/'gate.npz', x=x, delta=y, scale=np.maximum(x.std(0),.1))
            print('train successes baseline',sum(r['ending']=='success' for r in off),
                  'eligible',len(y),'gain/loss',sum(y>0),sum(y<0),flush=True)
        elif args.phase in ('train_multi', 'train_early'):
            # Known full-route paired Monte Carlo returns of both intervention
            # options from the same first broad warning. Off is the reference.
            off = read_rows(OUT/'train_rule.jsonl')
            broad_rows = collect(pool, panel, 'train', 'wide', 0, OUT / 'train_broad_recovery.jsonl')
            early = args.phase == 'train_early'
            warning_rows = collect(pool, panel, 'train', 'early', 0, OUT / 'train_early_recovery.jsonl') if early else broad_rows
            wide = [r for r in warning_rows if r['feature'] is not None]
            broad = {r['index']: r for r in broad_rows}
            base = {r['index']:r for r in off}
            narrow = {r['index']:r for r in read_rows(OUT/'train_recovery.jsonl')}
            narrow_base = {r['index']:r for r in read_rows(OUT/'train_rule.jsonl')}
            x = np.array([r['feature'] for r in wide])
            returns = []
            for r in wide:
                j=r['index']
                assert j in narrow or narrow_base[j]['feature'] is None
                arms = [narrow.get(j, base[j]), broad[j]]
                if early:
                    arms.append(r)
                returns.append([gain(base[j], arm) for arm in arms])
            y=np.array(returns)
            np.savez(OUT / ('gate_early.npz' if early else 'gate_multi.npz'), x=x, delta=y, scale=np.maximum(x.std(0),.1))
            print('multi options encounters',len(y),'rescues',np.sum(y>0,axis=0),'losses',np.sum(y<0,axis=0),flush=True)
            if early:
                protocol = dict(
                    training_split='train', indices=[r['index'] for r in panel],
                    route_counts=dict(training=len(panel), first_warning=len(y)),
                    camera='Two noisy calibrated optical projections, localized swarm and segmented lumen masks',
                    guidance='Registered sparse branch landmarks and final goal',
                    action_interval_s=.5, physics_dt_s=.1, active_speed_mm_s=1.5,
                    action='Rule reference or two-view optical recovery reference, same bounded actuator',
                    method='Paired episodic Monte Carlo control at one initial warning, 15-neighbor option values',
                    features='Current warning clearance, projected free space, measured progress and drift, direction and speed',
                    reward='Terminal first-contact-free goal success',
                    option_clearance_mm=[.24, .48, .84],
                    validation_thresholds=[-.05, .0, .075, .15, .25],
                    selection='Validation rescues minus 1.5 times losses, with fewer losses then higher threshold breaking ties')
                (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        elif args.phase == 'validation':
            off = collect(pool,panel,'test','off',0,assessment/'validation_rule.jsonl')
            on = collect(pool,panel,'test','on',0,assessment/'validation_recovery.jsonl')
            arms = {'off': off, 'on': on}
            if (OUT / 'gate_multi.npz').exists():
                arms['wide'] = collect(pool, panel, 'test', 'wide', 0, assessment / 'validation_broad_recovery.jsonl')

            if (OUT / 'gate_early.npz').exists():
                arms['early'] = collect(pool, panel, 'test', 'early', 0, assessment / 'validation_early_recovery.jsonl')

            def stats(rows):
                deltas = [gain(a, b) for a, b in zip(off, rows)]
                rescue = sum(d > 0 for d in deltas)
                loss = sum(d < 0 for d in deltas)
                return dict(success=sum(r['ending'] == 'success' for r in rows),
                            rescue=rescue, loss=loss, score=rescue - 1.5 * loss)

            options = []
            policies = {}
            for mode, trigger in (('fitted', 'off'), ('multi', 'wide'), ('early_multi', 'early')):
                if trigger not in arms:
                    continue
                feature_rows = arms[trigger]
                estimates = [
                    None if row['feature'] is None else
                    np.atleast_1d(estimate_gain(np.asarray(row['feature']), gate_model(mode)))
                    for row in feature_rows]
                for threshold in (-.05, .0, .075, .15, .25):
                    rows = []
                    for i, value in enumerate(estimates):
                        arm = 'off'
                        if value is not None and value.max() > threshold:
                            arm = ('on', 'wide', 'early')[int(value.argmax())]
                        rows.append(dict(arms[arm][i], arm=arm))
                    options.append(dict(mode=mode, threshold=threshold, **stats(rows)))
                    policies[mode, threshold] = rows
            selected = max(options, key=lambda r: (r['score'], -r['loss'], r['threshold']))
            chosen_rows = policies[selected['mode'], selected['threshold']]
            with (assessment / 'validation_fitted.jsonl').open('w') as f:
                for row in chosen_rows:
                    f.write(json.dumps(row) + '\n')
            report = dict(selected=selected, validation=options,
                          validation_indices=[r['index'] for r in panel],
                          weight_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('gate*.npz')},
                          fixed_options={name: stats(rows) for name, rows in arms.items()})
            (assessment / 'selection.json').write_text(json.dumps(report, indent=2))
            print(json.dumps({'selected': selected, 'fixed_options': report['fixed_options']}), flush=True)
        else:
            report = json.loads((assessment / 'selection.json').read_text())
            for name, digest in report['weight_hashes'].items():
                assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest
            selected = report['selected']
            if args.phase == 'confirm':
                assert set(report['validation_indices']).isdisjoint(r['index'] for r in panel)
                path = assessment / 'confirm_model.jsonl'
            else:
                assert report['validation_indices'] == [r['index'] for r in panel]
                path = assessment / 'validation_replayed.jsonl'
            data = collect(pool, panel, 'test', selected['mode'], selected['threshold'], path)
            if args.phase == 'check_validation':
                expected = read_rows(assessment / 'validation_fitted.jsonl')
                keys = ('index', 'ending', 'time_s', 'changes')
                assert all(all(row[k] == exp[k] for k in keys)
                           for row, exp in zip(data, expected, strict=True))
            print(args.phase, len(data), sum(r['ending'] == 'success' for r in data), flush=True)


if __name__ == '__main__':
    main()
