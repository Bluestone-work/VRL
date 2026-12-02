"""Calibrate forward arclength on dev using rules, then replay fixed validation tasks."""
import argparse
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.run_waypoint_pilot import dataset, rollout
from marl.v3.centerline_actions import ACTION_NAMES


def run_group(pool, tasks, arm, stream, stride=None):
    jobs = [(task, arm, None, 0., 41) for task in tasks]
    rows = []
    for row, _ in pool.imap_unordered(partial(rollout, stride=stride), jobs):
        row['stride_mm'] = stride
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        rows.append(row)
    return rows


def ranking(rows):
    return (sum(r['safe_success'] for r in rows), sum(r['success'] for r in rows),
            -sum(r['conflict'] for r in rows), -sum(r['T_last_deadline_scored_s'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    dev = dataset('dev')
    rng = np.random.default_rng(20261129)
    chosen = [dev[j] for j in rng.permutation(len(dev))[:15]]
    val = dataset('validation')
    assert {r['base_task_hash'] for r in chosen}.isdisjoint(r['base_task_hash'] for r in val)
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = dict(actions=ACTION_NAMES, dev=[r['base_task_hash'] for r in chosen],
                    validation=[r['base_task_hash'] for r in val], strides_mm=[.3, .5, .7],
                    selection='maximise safe successes, successes, then minimise conflicts, deadline-scored time; shorter stride breaks ties')
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    with mp.get_context('fork').Pool(args.workers) as pool:
        scores = {}
        with (args.out / 'dev.jsonl').open('w') as log:
            for stride in protocol['strides_mm']:
                rows = run_group(pool, chosen, 'centerline_rule', log, stride)
                scores[stride] = ranking(rows)
                print('dev', stride, scores[stride], flush=True)
        best = max(scores, key=lambda step: (scores[step], -step))
        (args.out / 'selection.json').write_text(json.dumps(dict(stride_mm=best, scores=scores), indent=2))
        with (args.out / 'validation.jsonl').open('w') as log:
            for arm in ('centerline_rule', 'waypoint', 'pursuit'):
                rows = run_group(pool, val, arm, log, best if arm == 'centerline_rule' else None)
                print('validation', arm, ranking(rows), flush=True)
