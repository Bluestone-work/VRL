"""Paired summaries for the current-aware reward and fixed-forward controller."""
import csv
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_panel import PROFILES
from scripts.v3.train_junction_guidance import DEST, SEEDS


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, rows):
    with path.open('w') as output:
        table = csv.DictWriter(output, list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def summarize(rows):
    n = len(rows)
    counts = np.asarray([r['action_counts'] for r in rows]).sum(axis=(0, 1))
    return dict(n=n, safe=sum(r['safe'] for r in rows), arrived=sum(r['success'] for r in rows),
                time_s=np.mean([r['time_s'] for r in rows]), wall_s=np.mean([r['wall_s'] for r in rows]),
                particle_events=sum(r['particle_events'] for r in rows),
                peer_conflict=sum(r['conflict'] for r in rows), forward_pct=100.*counts[0]/counts.sum())


def subsets(rows):
    yield 'all', rows
    for flow in PROFILES:
        yield flow, [r for r in rows if r['flow'] == flow]
    for upstream in (True, False):
        yield 'with_upstream' if upstream else 'no_upstream', [r for r in rows if bool(max(r['up_mm'])) == upstream]
    if 'seed' in rows[0]:
        for seed in SEEDS:
            yield f'seed_{seed}', [r for r in rows if r['seed'] == seed]


def main():
    output = DEST / 'current_preview'
    all_summaries = []
    paired = []
    forward = read(output/'forward.jsonl')
    fixed = {(r['task'], r['flow']): r for r in forward}
    assert len(fixed) == len(forward)
    for prefix, label in (('', 'rl'), ('demo_', 'demo_rl')):
        current_arm = 'fork_bc_current' if prefix else 'fork_current'
        old_arm = 'fork_bc_reward' if prefix else 'fork_reward'
        abl_arm = 'fork_bc_safety' if prefix else 'fork_safety'
        sources = [(DEST, old_arm), (output, current_arm), (DEST/'safety_preview', abl_arm)]
        panels = [json.loads((p/(prefix+'panels.json')).read_text())[a] for p,a in sources]
        def without_reward(row):
            return {k:v for k,v in row.items() if k!='reward_design'}
        for panel in panels[1:]:
            assert all([without_reward(r) for r in panel[k]] == [without_reward(r) for r in panels[0][k]]
                       for k in ('train','validation','test'))
        test_tasks = {r['id'] for r in panels[0]['test']}
        expected = set(product(test_tasks, PROFILES, SEEDS))
        for method in ('dqn','ppo'):
            by_design = {}
            for (path, arm), design in zip(sources, ('stage','current','safety')):
                if design=='safety' and (method=='ppo') != bool(prefix):
                    continue
                group = [r for r in read(path/(prefix+'test.jsonl')) if r['arm']==arm and r['method']==method]
                index = {(r['task'],r['flow'],r['seed']):r for r in group}
                assert len(group)==len(index) and set(index)==expected
                budgets = [r for r in read(path/(prefix+'train.jsonl')) if r['arm']==arm and r['method']==method]
                assert all(sum(r['steps'] for r in budgets if r['seed']==s)==14400 for s in SEEDS)
                by_design[design] = index
                for split, rows in subsets(group):
                    all_summaries.append(dict(method=method, training=label, design=design, subset=split, **summarize(rows)))
            by_design['forward'] = {key:fixed[key[:2]] for key in expected}
            for reference, ref in by_design.items():
                if reference == 'current':
                    continue
                cur = by_design['current']
                for flow in ('all', *PROFILES):
                    keys = [k for k in expected if flow=='all' or k[1]==flow]
                    for metric in ('safe','success','conflict'):
                        up = sum(cur[k][metric] and not ref[k][metric] for k in keys)
                        down = sum(ref[k][metric] and not cur[k][metric] for k in keys)
                        paired.append(dict(method=method, training=label, reference=reference,
                                           flow=flow, metric=metric, n=len(keys), false_to_true=up, true_to_false=down))
    assert len(forward) == len(test_tasks)*len(PROFILES) and {(r['task'],r['flow']) for r in forward}==set(product(test_tasks,PROFILES))
    for split, rows in subsets(forward):
        all_summaries.append(dict(method='forward',training='none',design='none',subset=split,**summarize(rows)))
    write(output/'metrics.csv', all_summaries)
    write(output/'paired_changes.csv', paired)


if __name__ == '__main__':
    main()
