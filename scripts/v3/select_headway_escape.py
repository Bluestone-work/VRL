"""Apply the registered Phase C addendum rule to the dev split (EXPERIMENT_PLAN.md).

Guards on both configuration sources, against `tpg`:
  success not worse by more than 2 percentage points
  tasks with a deadlock not worse by more than 2 percentage points
Among the survivors: lowest mean spacing violation (pair*s) summed over the two sources; ties within
0.05 pair*s go to the variant with fewer hold robot-seconds. If nobody survives, the gate is not
usable by default and Phases D-G run with `tpg`.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CANDIDATES = ['proposed', 'abl_hw_instant', 'abl_hw_swap_only', 'abl_hw_unbounded']
SOURCES = ['ordinary', 'shared']


def mean(d, key):
    return float(np.mean([float(r['executed'].get(key) or 0) for r in d.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--reference', default='tpg')
    ap.add_argument('--success-margin', type=float, default=.02)
    ap.add_argument('--deadlock-margin', type=float, default=.02)
    ap.add_argument('--tie', type=float, default=.05)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    by = defaultdict(dict)
    for line in a.runs.read_text().splitlines():
        r = json.loads(line)
        if 'error' not in r:
            by[(r['source'], r['arm'])][r['base_task_hash']] = r
    rec, table = {}, []
    for arm in [a.reference] + CANDIDATES:
        row = {'arm': arm}
        for src in SOURCES:
            d = by.get((src, arm))
            if not d:
                row[src] = None
                continue
            common = sorted(set(d) & set(by[(src, a.reference)]))
            d = {h: d[h] for h in common}
            row[src] = dict(n=len(d), success=mean(d, 'success'), deadlock=mean(d, 'deadlock'),
                            violation=mean(d, 'spacing_violation_pair_s'), hold=mean(d, 'tpg_hold_robot_s'),
                            conflict=mean(d, 'conflict'), T_last=mean(d, 'T_last_deadline_scored_s'))
        table.append(row)
        rec[arm] = row
    ref = rec[a.reference]
    verdicts = {}
    for arm in CANDIDATES:
        row = rec[arm]
        fails = []
        for src in SOURCES:
            if row[src] is None:
                fails.append(f'{src}: not run'); continue
            ds = row[src]['success'] - ref[src]['success']
            dd = row[src]['deadlock'] - ref[src]['deadlock']
            if ds < -a.success_margin - 1e-9:
                fails.append(f'{src}: success {ds * 100:+.1f} pp')
            if dd > a.deadlock_margin + 1e-9:
                fails.append(f'{src}: deadlock {dd * 100:+.1f} pp')
        viol = sum(row[src]['violation'] for src in SOURCES if row[src])
        hold = sum(row[src]['hold'] for src in SOURCES if row[src])
        verdicts[arm] = dict(passes=not fails, fails=fails, violation_sum=viol, hold_sum=hold)
    ok = [k for k, v in verdicts.items() if v['passes']]
    best = None
    if ok:
        best = min(ok, key=lambda k: verdicts[k]['violation_sum'])
        close = [k for k in ok if verdicts[k]['violation_sum'] <= verdicts[best]['violation_sum'] + a.tie]
        if len(close) > 1:
            best = min(close, key=lambda k: verdicts[k]['hold_sum'])
    print(f"{'arm':>18} " + ' '.join(f'{src[:8]:>26}' for src in SOURCES) + '   violation sum   verdict')
    for arm in [a.reference] + CANDIDATES:
        row = rec[arm]
        cells = []
        for src in SOURCES:
            c = row[src]
            cells.append('—'.rjust(26) if not c else
                         f"succ {c['success'] * 100:5.1f} dl {c['deadlock'] * 100:4.1f} viol {c['violation']:5.2f}")
        v = verdicts.get(arm)
        tag = '' if v is None else ('PASS' if v['passes'] else 'FAIL: ' + '; '.join(v['fails']))
        tot = '' if v is None else f"{v['violation_sum']:13.3f}"
        print(f'{arm:>18} ' + ' '.join(cells) + f'{tot}   {tag}')
    print('\nselected:', best or f'none — Phases D-G use {a.reference}')
    if a.out:
        a.out.write_text(json.dumps(dict(rule='EXPERIMENT_PLAN.md Phase C addendum', reference=a.reference,
                                         margins=dict(success=a.success_margin, deadlock=a.deadlock_margin, tie=a.tie),
                                         cells=rec, verdicts=verdicts, selected=best), indent=1, default=float))


if __name__ == '__main__':
    main()
