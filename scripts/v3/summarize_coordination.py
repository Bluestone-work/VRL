"""Summarise Phase C runs per (source, arm): four metrics with two-level CIs, holds, drift, schedule stats."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.analyze_configuration import two_level, mcnemar, verdict

KEYS = ['success', 'safe_success', 'T_last_deadline_scored_s', 'conflict', 'spacing_violation_pair_s', 'lost_any',
        'tpg_hold_robot_s', 'deadlock', 'wall_contact_robot_s', 'shield_intervention_steps', 'headway_holds',
        'schedule_switches', 'violation_per_exposed_pair_s']


def v(r, k):
    x = r['executed'].get(k)
    return np.nan if x is None else float(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', type=Path, required=True); ap.add_argument('--out', type=Path)
    ap.add_argument('--reference', default='tpg'); ap.add_argument('--hyp', action='store_true')
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.runs.read_text().splitlines()]
    err = [r for r in rows if 'error' in r]; rows = [r for r in rows if 'error' not in r]
    by = defaultdict(dict)
    for r in rows:
        by[(r['source'], r['arm'])][r['base_task_hash']] = r
    res = dict(rows=len(rows), errors=len(err), cells={}, paired={})
    for (src, arm), d in sorted(by.items()):
        rec = {'n': len(d)}
        for k in KEYS:
            g = defaultdict(list)
            for r in d.values():
                g[r['task']['anatomy']].append(v(r, k))
            vals = np.concatenate([np.asarray(x) for x in g.values()])
            if np.all(np.isnan(vals)):
                rec[k] = None; continue
            g = {kk: [x for x in vv if np.isfinite(x)] for kk, vv in g.items()}
            g = {kk: vv for kk, vv in g.items() if vv}
            m, lo, hi = two_level(g, B=4000)
            rec[k] = dict(mean=m, lo=lo, hi=hi)
        dr = [v(r, 'hold_drift_mean_mm') for r in d.values()]; dm = [v(r, 'hold_drift_max_mm') for r in d.values()]
        rec['hold_drift_mean_mm'] = float(np.nanmean(dr)) if np.isfinite(dr).any() else None
        rec['hold_drift_max_mm_p90'] = float(np.nanpercentile(dm, 90)) if np.isfinite(dm).any() else None
        rec['acyclic_rate'] = float(np.mean([r['executed']['schedule_acyclic'] for r in d.values()]))
        rec['ccbs_fallback_rate'] = float(np.mean([r['executed'].get('ccbs_fallback_to_tpg', False) for r in d.values()]))
        res['cells'][f'{src}|{arm}'] = rec
        ref = by.get((src, a.reference))
        if ref and arm != a.reference:
            pr = {}
            for k in ['success', 'safe_success', 'T_last_deadline_scored_s', 'conflict', 'spacing_violation_pair_s', 'lost_any']:
                g = defaultdict(list); common = sorted(set(d) & set(ref))
                for h in common:
                    g[d[h]['task']['anatomy']].append(v(d[h], k) - v(ref[h], k))
                m, lo, hi = two_level(g, B=4000)
                pr[k] = dict(n=len(common), diff=m, lo=lo, hi=hi)
                if k in ('success', 'safe_success', 'conflict', 'lost_any'):
                    p, w, l = mcnemar([v(d[h], k) > .5 for h in common], [v(ref[h], k) > .5 for h in common])
                    pr[k].update(mcnemar_p=p, arm_only=w, ref_only=l)
            res['paired'][f'{src}|{arm}-{a.reference}'] = pr
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, default=float))
    f = lambda c, k, sc=1: '—' if c.get(k) is None else f"{sc*c[k]['mean']:.1f}"
    print(f"rows {len(rows)} errors {len(err)}")
    print('| source | arm | n | success % | safe % | T_last s | conflict % | viol pair·s | lost % | hold robot·s | deadlock % | hold drift mm | drift max p90 | acyclic | switches |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key, c in res['cells'].items():
        src, arm = key.split('|')
        print(f"| {src} | {arm} | {c['n']} | {f(c,'success',100)} | {f(c,'safe_success',100)} | {f(c,'T_last_deadline_scored_s')} | {f(c,'conflict',100)} | "
              f"{f(c,'spacing_violation_pair_s')} | {f(c,'lost_any',100)} | {f(c,'tpg_hold_robot_s')} | {f(c,'deadlock',100)} | "
              f"{'—' if c['hold_drift_mean_mm'] is None else round(c['hold_drift_mean_mm'],3)} | {'—' if c['hold_drift_max_mm_p90'] is None else round(c['hold_drift_max_mm_p90'],2)} | {c['acyclic_rate']:.2f} | {f(c,'schedule_switches')} |")
    for key, pr in res['paired'].items():
        print(key, {k: (round(x['diff'], 3), round(x['lo'], 3), round(x['hi'], 3)) for k, x in pr.items()})


if __name__ == '__main__':
    main()
