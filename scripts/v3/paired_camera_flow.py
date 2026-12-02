"""Development diagnostic using a matched pre-change trajectory and frozen visual policies."""
import argparse
import csv
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.local_camera_pilot import OUT, PANEL, SEEDS, episode

FACTORS = (.5, 1., 2.)
SWITCH_S = .5


def run(job):
    row, method, seed, weights, factor = job
    result, _ = episode((row, 'original', method, 12, seed, weights, 0., False),
                        flow_change=(SWITCH_S, factor))
    return dict(result, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--out', type=Path, default=OUT.parent/'CAMERA_FLOW_CHECK')
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = [r for r in json.loads(PANEL.read_text())['validation'] if r['suite']=='ordinary']
    jobs = []
    for method in ('rule','dqn','ppo'):
        for seed in ((0,) if method=='rule' else SEEDS):
            weights = None
            if method != 'rule':
                ck = torch.load(OUT/f'{method}_12_{seed}.pt',map_location='cpu',weights_only=True)
                weights = {k:v.numpy() for k,v in ck['model'].items()}
            jobs.extend((r,method,seed,weights,f) for r in panel for f in FACTORS)
    with mp.get_context('fork').Pool(args.workers) as pool:
        rows = pool.map(run,jobs)
    matched, groups = defaultdict(list), defaultdict(list)
    for r in rows:
        matched[r['task'],r['method'],r['seed']].append(r)
        groups[r['method'],r['flow_factor']].append(r)
    for cases in matched.values():
        assert {r['flow_factor'] for r in cases}==set(FACTORS)
        assert len({(r['prefix_hash'],r['key'],r['station'],r['exposed']) for r in cases})==1
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'replays.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (args.out/'summary.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['method','flow_multiplier','episodes','exposed','safe','reached','wall_contact_episodes','deadline_scored_s'])
        for (method,factor),g in sorted(groups.items()):
            writer.writerow([method,factor,len(g),sum(r['exposed'] for r in g),sum(r['safe'] for r in g),
                             sum(r['success'] for r in g),sum(r['wall_s']>1.e-12 for r in g),round(np.mean([r['time_s'] for r in g]),3)])
    print(len(rows),'replays;',len(matched),'matched triplets')


if __name__ == '__main__':
    main()
