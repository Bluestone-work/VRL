"""Phase E: run the registered pilot grid (8 variants x 3 seeds) one training run at a time.

Budget per run is the registered one (40 iterations x 12 episodes). A run is skipped when its log
already holds that many iterations, so the grid resumes after an interruption.
"""
from __future__ import annotations

import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ['full', 'no_prediction', 'no_sigma', 'no_neighbours', 'no_interaction_reward', 'no_history',
            'no_randomisation', 'fixed_size']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'research/NMI_V3/RL_RESULTS/pilots')
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--iterations', type=int, default=40)
    ap.add_argument('--episodes-per-iter', type=int, default=12)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--predictor', default='ls')
    ap.add_argument('--ensemble', default='')
    ap.add_argument('--python', default=sys.executable)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    variants = [v for v in a.variants.split(',') if v]
    seeds = [int(s) for s in a.seeds.split(',') if s]
    grid = [(v, s) for v in variants for s in seeds]
    print(f'{len(grid)} runs: {len(variants)} variants x {len(seeds)} seeds, '
          f'{a.iterations} x {a.episodes_per_iter} episodes each', flush=True)
    for k, (variant, seed) in enumerate(grid, 1):
        log = a.out / f'train_{variant}_s{seed}.jsonl'
        done = sum(1 for _ in log.open()) if log.exists() else 0
        if done >= a.iterations:
            print(f'[{k}/{len(grid)}] {variant} s{seed}: already {done} iterations, skipped', flush=True)
            continue
        cmd = [a.python, str(ROOT / 'scripts/v3/train_local_rl.py'),
               '--tasks', str(ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/tasks_dev.json'),
               '--configs', str(ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/dev_runs.jsonl'),
               '--holdout-sets', str(ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/tasks_validation.json'),
               str(ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/tasks_test.json'),
               '--variant', variant, '--seed', str(seed), '--iterations', str(a.iterations - done),
               '--episodes-per-iter', str(a.episodes_per_iter), '--workers', str(a.workers),
               '--predictor', a.predictor, '--out', str(a.out)]
        if a.ensemble:
            cmd += ['--ensemble', a.ensemble]
        t0 = time.monotonic()
        print(f'[{k}/{len(grid)}] {variant} s{seed}: {a.iterations - done} iterations to go', flush=True)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (a.out / f'stdout_{variant}_s{seed}.log').write_text(r.stdout + '\n' + r.stderr)
        rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
        last = rows[-5:]
        if r.returncode != 0:
            print(f'    FAILED (exit {r.returncode}); see stdout_{variant}_s{seed}.log', flush=True)
        else:
            print(f'    done in {(time.monotonic() - t0) / 60:.1f} min, last 5 iterations: '
                  f"success {sum(x['success'] for x in last) / max(len(last), 1):.3f}, "
                  f"violation {sum(x['violation'] for x in last) / max(len(last), 1):.3f}", flush=True)


if __name__ == '__main__':
    main()
