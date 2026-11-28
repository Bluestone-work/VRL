"""Phase E decision: apply the registered pilot rule to the training logs.

Rule (research/NMI_V3/LOCAL_INTERACTION_RL.md, registered before the runs): a variant is carried to
Phase F only if, over its 3 seeds in the last 5 iterations, it beats the pursuit arm on the same
configurations in mean success by at least 2 percentage points without raising the mean spacing
violation. The pursuit baseline must come from the same episode distribution the training used
(latency 1-3 steps, variation 0.5-1.0) — `eval_local_rl.py --arms pursuit`.
"""
from __future__ import annotations

import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ['success', 'safe_success', 'T_last', 'violation', 'lost']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilots', type=Path, required=True)
    ap.add_argument('--baseline', type=Path, required=True, help='eval_local_rl.py output with the pursuit arm')
    ap.add_argument('--last', type=int, default=5)
    ap.add_argument('--success-margin', type=float, default=.02)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    base = [json.loads(l) for l in a.baseline.read_text().splitlines()]
    base = [r for r in base if 'error' not in r and r['arm'] == 'pursuit']
    if not base:
        raise SystemExit(f'no pursuit rows in {a.baseline}')
    ref = dict(n=len(base),
               success=float(np.mean([r['executed']['success'] for r in base])),
               safe_success=float(np.mean([r['executed']['safe_success'] for r in base])),
               T_last=float(np.mean([r['executed']['T_last_deadline_scored_s'] for r in base])),
               violation=float(np.mean([r['executed']['spacing_violation_pair_s'] for r in base])),
               lost=float(np.mean([r['executed']['lost_any'] for r in base])))
    runs = defaultdict(dict)
    for f in sorted(a.pilots.glob('train_*.jsonl')):
        stem = f.stem[len('train_'):]
        variant, seed = stem.rsplit('_s', 1)
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        if rows:
            runs[variant][int(seed)] = rows
    out = dict(rule='LOCAL_INTERACTION_RL.md Phase E', last_iterations=a.last, success_margin=a.success_margin,
               pursuit=ref, variants={})
    print(f"pursuit baseline on {ref['n']} randomised draws: success {ref['success'] * 100:.1f}%, "
          f"safe {ref['safe_success'] * 100:.1f}%, T_last {ref['T_last']:.0f}s, violation {ref['violation']:.3f}")
    print(f"\n{'variant':>22} {'seeds':>6} {'iters':>6} " + ' '.join(f'{k:>10}' for k in KEYS) + '   verdict')
    for variant in sorted(runs):
        per_seed = {}
        for seed, rows in runs[variant].items():
            tail = rows[-a.last:]
            per_seed[seed] = {k: float(np.mean([r[k] for r in tail])) for k in KEYS}
        m = {k: float(np.mean([v[k] for v in per_seed.values()])) for k in KEYS}
        iters = min(len(r) for r in runs[variant].values())
        carried = (m['success'] >= ref['success'] + a.success_margin) and (m['violation'] <= ref['violation'] + 1e-9)
        why = []
        if m['success'] < ref['success'] + a.success_margin:
            why.append(f"success {(m['success'] - ref['success']) * 100:+.1f} pp")
        if m['violation'] > ref['violation'] + 1e-9:
            why.append(f"violation {m['violation'] - ref['violation']:+.3f}")
        out['variants'][variant] = dict(seeds=sorted(per_seed), iterations=iters, mean=m, per_seed=per_seed,
                                        carried=bool(carried), why=why)
        tag = 'CARRY to Phase F' if carried else 'drop: ' + ', '.join(why)
        print(f'{variant:>22} {len(per_seed):>6} {iters:>6} ' + ' '.join(f"{m[k]:10.3f}" for k in KEYS) + f'   {tag}')
    carried = [v for v, r in out['variants'].items() if r['carried']]
    out['carried'] = carried
    print('\ncarried:', ', '.join(carried) if carried else
          'none — the registered negative result applies: candidate selection on top of the classical '
          'controller does not improve the local layer')
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
