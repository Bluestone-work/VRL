"""Phase E/F evaluation: run the local-layer arms on identical episode draws.

The pilot rule in research/NMI_V3/LOCAL_INTERACTION_RL.md compares a learned policy with the classical
controller "on the same configurations". Training episodes randomise the image latency (1-3 steps) and
the patient-level variation (0.5-1.0), so the comparison needs the same draws for every arm: this
script generates the draws once from --seed and replays them for each arm.

Arms: 'pursuit' (the rule-based controller), 'fixed0' (the policy architecture restricted to the
classical candidate, which must reproduce pursuit exactly) and any number of policy checkpoints given
as name=path:variant.
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, sys, time, traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KEYS = ['success', 'safe_success', 'T_last_deadline_scored_s', 'spacing_violation_pair_s', 'conflict',
        'lost_any', 'wall_contact_robot_s', 'tpg_hold_robot_s']


def _episode(job):
    task_doc, config_row, arm, spec, draw = job
    try:
        from marl.v3.execute import run_configuration
        from marl.v3.scene import BaseTask, SceneBuilder
        from scripts.make_nmi_figures_v3 import config_from
        scene = SceneBuilder(BaseTask(**task_doc['task']))
        kw = dict(coordination='proposed:swap_only', hold_mode='station',
                  latency_steps=draw['latency'], variation=draw['variation'])
        if arm == 'pursuit':
            summary, _ = run_configuration(scene, config_from(config_row), local='pursuit', **kw)
        else:
            import torch
            from marl.v3.local_rl import RLController, make_policy
            torch.set_num_threads(1)
            policy = None
            if arm != 'fixed0':
                path, variant = spec
                policy = make_policy(variant)
                policy.load_state_dict(torch.load(path, map_location='cpu'))
                policy.eval()
            mode = 'fixed0' if arm == 'fixed0' else 'greedy'
            summary, _ = run_configuration(scene, config_from(config_row), local=arm,
                                           controller_factory=lambda ep, ctx: RLController(
                                               ep, ctx, policy, mode=mode, record=False, seed=draw['seed']), **kw)
        scene.close()
        return dict(arm=arm, base_task_hash=task_doc['base_task_hash'], anatomy=task_doc['task']['anatomy'],
                    draw=draw, executed={k: summary.get(k) for k in KEYS},
                    candidate_counts=summary.get('candidate_counts'), n=config_row['configuration']['n'])
    except Exception:
        return dict(arm=arm, base_task_hash=task_doc['base_task_hash'], error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, default=ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/tasks_dev.json')
    ap.add_argument('--configs', type=Path, default=ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/dev_runs.jsonl')
    ap.add_argument('--config-arm', default='proposed')
    ap.add_argument('--policies', nargs='*', default=[], help='name=path:variant')
    ap.add_argument('--arms', default='pursuit')
    ap.add_argument('--draws', type=int, default=120, help='episode draws (task, latency, variation)')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    tasks = {t['base_task_hash']: t for t in json.loads(a.tasks.read_text())['tasks']}
    cfgs = {}
    for line in a.configs.read_text().splitlines():
        r = json.loads(line)
        if 'error' not in r and r.get('arm') == a.config_arm and 'configuration' in r and r['base_task_hash'] in tasks:
            cfgs[r['base_task_hash']] = r
    keys = sorted(cfgs)
    rng = np.random.default_rng(a.seed)
    draws = [dict(task=keys[i % len(keys)], latency=int(rng.integers(1, 4)), variation=float(rng.uniform(.5, 1.)),
                  seed=int(rng.integers(1 << 30))) for i in range(a.draws)]
    arms = [x for x in a.arms.split(',') if x]
    specs = {}
    for p in a.policies:
        name, rest = p.split('=', 1); path, variant = rest.rsplit(':', 1)
        specs[name] = (path, variant); arms.append(name)
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            if 'error' not in r:
                done.add((r['arm'], r['base_task_hash'], r['draw']['seed']))
    jobs = [(tasks[d['task']], cfgs[d['task']], arm, specs.get(arm), d)
            for arm in arms for d in draws if (arm, d['task'], d['seed']) not in done]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} episodes: {len(arms)} arms x {len(draws)} draws', flush=True)
    t0 = time.monotonic()
    with mp.get_context('spawn').Pool(a.workers) as pool, open(a.out, 'a') as fh:
        for k, r in enumerate(pool.imap_unordered(_episode, jobs), 1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            if k % 20 == 0 or k == len(jobs):
                print(f'[{k}/{len(jobs)}] {time.monotonic() - t0:.0f}s', flush=True)
    rows = [json.loads(l) for l in a.out.read_text().splitlines()]
    err = [r for r in rows if 'error' in r]
    by = defaultdict(dict)
    for r in rows:
        if 'error' not in r:
            by[r['arm']][(r['base_task_hash'], r['draw']['seed'])] = r
    print(f'\nerrors {len(err)}')
    print('| arm | n | ' + ' | '.join(KEYS) + ' |')
    print('|---|---:|' + '---:|' * len(KEYS))
    for arm in arms:
        d = by.get(arm, {})
        if not d:
            continue
        vals = [np.mean([float(r['executed'].get(k) or 0) for r in d.values()]) for k in KEYS]
        print(f'| {arm} | {len(d)} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' |')
    ref = by.get('pursuit')
    for arm in arms:
        if arm == 'pursuit' or arm not in by or not ref:
            continue
        common = sorted(set(by[arm]) & set(ref))
        if not common:
            continue
        diff = {k: float(np.mean([float(by[arm][c]['executed'].get(k) or 0) - float(ref[c]['executed'].get(k) or 0)
                                  for c in common])) for k in KEYS}
        print(f'{arm} − pursuit (n={len(common)}): ' + ', '.join(f'{k} {v:+.3f}' for k, v in diff.items()))


if __name__ == '__main__':
    main()
