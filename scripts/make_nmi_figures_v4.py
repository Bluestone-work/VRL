"""NMI figure set v4: hierarchical navigation of multiple magnetic clusters in vascular trees.

Story: a global layer reads the vessel topology as a graph and decides how many clusters to deploy,
where to release them and in which order; a local layer keeps the deployed clusters apart while flow
and the tree geometry push them together. Four metrics: navigation safety (contact-free success),
navigation success, delivery time, interaction-conflict rate.

Every number comes from a result file under research/NMI_V3/ and every panel writes its source data as
CSV next to the figure. Panels for phases that have not run are not drawn.

usage: make_nmi_figures_v4.py --out ~/桌面/VRL_NMI_figures_v4 [--only fig1,fig3]
"""
from __future__ import annotations

import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_nmi_figures_v3 import (BASE, CL, GRID, INK, INK2, INK3, MM, PROPOSED, TARGET, VESSEL, W2,  # noqa: E402
                                         clean, config_from, draw_config, draw_tree, flabel, ftitle, load_runs,
                                         plane, save, scene_for, two_level, val, write_csv)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

CFG = ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS'
CRD = ROOT / 'research/NMI_V3/COORDINATION_RESULTS'
D_SAFE = 2.0
HOLD_BAND = 2.8
METRICS = [('safe_success', 'Navigation safety\n(contact-free success, %)', 100.),
           ('success', 'Navigation success (%)', 100.),
           ('T_last_deadline_scored_s', 'Delivery time\n(last arrival, s)', 1.),
           ('conflict', 'Interaction conflicts\n(tasks with a violation, %)', 100.)]
GLOBAL_ARMS = [('fixedN_root', 'Fixed N = 3\nroot release'), ('fixedN_random', 'Fixed N = 3\nrandom release'),
               ('fixedN_opt', 'Fixed N = 3\noptimised release'), ('adaptiveN_root', 'Graph-chosen N\nroot release'),
               ('adaptiveN_opt_time', 'Graph-chosen N\ntime-only cost'), ('proposed', 'Proposed\njoint planning'),
               ('exact', 'Exact reference')]
COORD_ARMS = [('none', 'No coordination'), ('tpg', 'Passage order (TPG)'), ('stpg', 'Switchable TPG'),
              ('ccbs', 'Continuous-time precedence'), ('proposed_no_headway', 'Progress-aware switching'),
              ('proposed', 'Proposed spacing gate')]
HW_ARMS = [('proposed', 'Proposed\n(cap, swap, give up)'), ('abl_hw_instant', 'w/o engagement memory'),
           ('abl_hw_swap_only', 'w/o give-up'), ('abl_hw_unbounded', 'w/o hold cap')]


FIGS = {}


def cell(summary, src, arm, key):
    c = summary['cells'][f'{src}|{arm}'].get(key)
    return (np.nan, np.nan, np.nan) if c is None else (c['mean'], c['lo'], c['hi'])


def bars_with_ci(ax, labels, vals, color, scale=1., horizontal=True, fmt='{:.1f}'):
    y = np.arange(len(labels))
    m = np.array([v[0] for v in vals]) * scale
    lo = np.array([v[1] for v in vals]) * scale
    hi = np.array([v[2] for v in vals]) * scale
    cols = color if isinstance(color, list) else [color] * len(labels)
    if horizontal:
        ax.barh(y, m, height=.62, color=cols, zorder=3)
        ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt='none', ecolor=INK2, elinewidth=.6, capsize=1.6, zorder=4)
        ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    else:
        ax.bar(y, m, width=.62, color=cols, zorder=3)
        ax.errorbar(y, m, yerr=[m - lo, hi - m], fmt='none', ecolor=INK2, elinewidth=.6, capsize=1.6, zorder=4)
        ax.set_xticks(y); ax.set_xticklabels(labels)
    return m


def pair_distance_trace(task_doc, config_row, coordination, cache):
    """Minimum pairwise cluster distance over an executed episode (cached as CSV)."""
    if cache.exists():
        d = np.loadtxt(cache, delimiter=',', skiprows=1)
        return d[:, 0], d[:, 1]
    from marl.v3.execute import run_configuration
    from marl.v3.scene import BaseTask, SceneBuilder
    sb = SceneBuilder(BaseTask(**task_doc['task']))
    _, trace = run_configuration(sb, config_from(config_row), coordination=coordination,
                                 hold_mode='station' if coordination != 'none' else 'zero', record_trace=True)
    sb.close()
    t, dmin = [], []
    for f in trace:
        P = np.asarray(f['pos']); act = np.asarray(f['active'], bool)
        ds = [np.linalg.norm(P[i] - P[j]) for i in range(len(P)) for j in range(i + 1, len(P)) if act[i] and act[j]]
        if ds:
            t.append(f['t']); dmin.append(min(ds))
    t, dmin = np.asarray(t), np.asarray(dmin)
    with open(cache, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['t_s', 'min_pair_distance_mm']); w.writerows(zip(t.round(2), dmin.round(4)))
    return t, dmin


def fig1(out):
    runs = load_runs(CFG / 'test_runs.jsonl')
    tasks = {t['base_task_hash']: t for t in json.loads((CFG / 'tasks_test.json').read_text())['tasks']}
    BRANCHED = ('coronary_lm_bifurcation', 'carotid_bifurcation', 'ica_terminus_t', 'mca_m1_lvo',
                'hcc_portal_multifocal', 'pulmonary_saddle', 'basilar_vertebral')
    ok = [h for h, r in runs['proposed'].items() if r['configuration']['n'] >= 3
          and val(runs['fixedN_root'][h], 'spacing_violation_pair_s') > 10
          and tasks[h]['task']['anatomy'] in BRANCHED]
    pick = max(ok, key=lambda h: val(runs['fixedN_root'][h], 'spacing_violation_pair_s'))
    task = tasks[pick]
    sb, g = scene_for(task['task'])
    a0, a1 = plane(g)
    fig = plt.figure(figsize=(W2, 76 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1, .88],
                          left=.045, right=.985, top=.895, bottom=.19, wspace=.32, hspace=.58)

    ax = fig.add_subplot(gs[:, 0])                                  # a: the graph the planner reads
    draw_tree(ax, g, a0, a1, lw=1.7)
    from marl.v3.configuration import Planner
    pl = Planner(g, sb.targets, sb.root_station)
    cands = sorted({int(s) for j in range(len(sb.targets)) for s in pl.candidates_for(j, 'ancestor')})
    C = g.points[cands]
    ax.plot(C[:, a0], C[:, a1], 'o', ms=2.1, mfc='none', mec=INK3, mew=.45, zorder=4)
    T = g.points[sb.targets]
    ax.plot(T[:, a0], T[:, a1], 'o', ms=4.6, mfc=TARGET, mec='white', mew=.5, zorder=7)
    r = g.points[sb.root_station]
    ax.plot(r[a0], r[a1], 's', ms=4.4, mfc=INK, mec='white', mew=.5, zorder=7)
    ax.legend(handles=[Line2D([], [], ls='none', marker='s', ms=3.4, mfc=INK, mec='none', label='Catheter root'),
                       Line2D([], [], ls='none', marker='o', ms=3.4, mfc=TARGET, mec='none', label='Delivery targets'),
                       Line2D([], [], ls='none', marker='o', ms=3.4, mfc='none', mec=INK3, label='Release candidates'),
                       Line2D([], [], color=VESSEL, lw=2, label='Vessel segments (edge width = lumen)')],
              loc='upper left', bbox_to_anchor=(-.04, -.015), handletextpad=.5, labelspacing=.28)
    ax.set_title(f"Vessel topology as a station graph\n{len(g.points)} stations, {len(sb.targets)} targets",
                 loc='left', color=INK2)
    flabel(fig, 'a', .012, .985)

    axb = fig.add_subplot(gs[:, 1])                                 # b: what the global layer decided
    row = runs['proposed'][pick]
    draw_config(axb, g, sb, row, a0, a1, lw=1.7)
    cfg = row['configuration']
    rel = [0. if x is None else float(x) for x in cfg['release_times']]
    axb.set_title('Graph planner output: how many clusters,\nwhere released, in which order', loc='left', color=INK2)
    axb.legend(handles=[Line2D([], [], color=CL[c], lw=1.7,
                               label=f"Cluster {c + 1}: {len(cfg['tours'][c])} target(s), released {rel[c]:.0f} s")
                        for c in range(cfg['n'])] +
                       [Line2D([], [], ls='none', marker='^', ms=4, mfc=INK3, mec='none', label='Release station')],
               loc='upper left', bbox_to_anchor=(-.04, -.015), handletextpad=.5, labelspacing=.28)
    flabel(fig, 'b', .325, .985)

    axc = fig.add_subplot(gs[0, 2])                                 # c: the interaction constraint, measured
    cache = out / 'fig1c_pair_distance.csv'
    t, dmin = pair_distance_trace(task, runs['fixedN_root'][pick], 'tpg', cache)
    axc.axhspan(0, D_SAFE, color='#f3c9bb', alpha=.75, lw=0, zorder=1)
    axc.axhspan(D_SAFE, HOLD_BAND, color='#fbe6c8', alpha=.8, lw=0, zorder=1)
    axc.plot(t, dmin, color=INK, lw=.8, zorder=4)
    axc.axhline(D_SAFE, color='#c0392b', lw=.7, ls='--', zorder=5)
    axc.axhline(HOLD_BAND, color='#b07b1e', lw=.7, ls=':', zorder=5)
    axc.text(t.max() * .99, D_SAFE - .15, 'interference threshold $d_{safe}$ = 2 mm', ha='right', va='top',
             color='#8d2b1f', fontsize=5.6)
    axc.text(t.max() * .99, HOLD_BAND + .12, 'spacing-gate band 2.8 mm', ha='right', va='bottom',
             color='#8a5f12', fontsize=5.6)
    axc.fill_between(t, 0, 8., where=dmin < D_SAFE, color='#c0392b', alpha=.10, lw=0, zorder=2)
    viol = float(np.trapz((dmin < D_SAFE).astype(float), t))
    axc.set_xlabel('Mission time (s)'); axc.set_ylabel('Minimum cluster\nseparation (mm)')
    axc.set_ylim(0, 8.); axc.set_xlim(0, t.max())
    clean(axc, 'y')
    axc.set_title(f'Flow and shared corridors push clusters together\n'
                  f'(same task, three clusters released at the root: {viol:.0f} s below threshold)',
                  loc='left', color=INK2)
    flabel(fig, 'c', .645, .985)

    axd = fig.add_subplot(gs[1, 2]); axd.axis('off')                # d: the four metrics
    rows = [('Navigation safety', 'every target reached before the deadline with no wall contact'),
            ('Navigation success', 'every target reached within tolerance before the deadline'),
            ('Delivery time', 'last target arrival, deadline-scored (a failed task scores the deadline)'),
            ('Interaction conflicts', f'any cluster pair closer than $d_{{safe}}$ = {D_SAFE:.0f} mm during execution')]
    axd.text(0, 1.10, 'Four optimisation metrics', fontsize=6.8, color=INK, va='top', fontweight='bold')
    for i, (k, v) in enumerate(rows):
        top = .92 - i * .235
        axd.add_patch(FancyBboxPatch((0, top - .20), 1, .20, boxstyle='round,pad=0.003,rounding_size=0.015',
                                     fc='#f4f6f9', ec='none', transform=axd.transAxes, zorder=1))
        axd.text(.02, top - .035, k, fontsize=6.3, color=INK, va='center', fontweight='bold', zorder=3)
        axd.text(.02, top - .135, v, fontsize=5.6, color=INK2, va='center', zorder=3)
    axd.set_xlim(0, 1); axd.set_ylim(0, 1)
    flabel(fig, 'd', .645, .455)

    write_csv(out, 'fig1b_configuration', ['cluster', 'targets', 'release_station', 'release_time_s'],
              [[c + 1, ' '.join(map(str, cfg['tours'][c])), cfg['release_stations'][c], round(rel[c], 1)]
               for c in range(cfg['n'])])
    save(fig, out, 'fig1', f"""
Fig. 1 | Hierarchical navigation of multiple magnetic clusters in a vascular tree.
a, The planning graph of one anatomy ({task['task']['anatomy']}, seed {task['task']['seed']}): stations, lumen-weighted
segments, the catheter root, the delivery targets and every feasible release station.
b, The global layer's decision for this task, read from research/NMI_V3/CONFIGURATION_RESULTS/test_runs.jsonl
(arm 'proposed'): the number of clusters, the target allocation, the release stations and the release order.
c, Measured minimum pairwise separation during one execution of the same task with all three clusters released at
the root (passage-order coordination, pure-pursuit local controller): flow and the shared trunk hold the clusters
inside the interference threshold for {viol:.0f} s.
d, The four metrics optimised and reported throughout (definitions: research/NMI_V3/FOUR_METRIC_DEFINITIONS.md).
""")


FIGS['fig1'] = fig1


def fig2(out):
    runs = load_runs(CFG / 'test_runs.jsonl')
    S = json.loads((CFG / 'test_summary.json').read_text())
    tasks = {t['base_task_hash']: t for t in json.loads((CFG / 'tasks_test.json').read_text())['tasks']}
    prop, exact = runs['proposed'], runs['exact']
    keys = sorted(prop)
    n_star = np.array([prop[h]['configuration']['n'] for h in keys])
    m = np.array([tasks[h]['task']['n_targets'] for h in keys])
    fig = plt.figure(figsize=(W2, 54 * MM))
    gs = fig.add_gridspec(1, 4, left=.055, right=.99, top=.80, bottom=.17, wspace=.46)

    ax = fig.add_subplot(gs[0, 0])                                   # a: how many clusters the graph chooses
    ks, cnt = np.unique(n_star, return_counts=True)
    ax.bar(ks, cnt, width=.62, color=PROPOSED, zorder=3)
    for k, c in zip(ks, cnt):
        ax.text(k, c + 1.2, f'{c}', ha='center', fontsize=5.8, color=INK2)
    ax.set_xticks(ks); ax.set_xlabel('Clusters deployed $N^*$'); ax.set_ylabel('Tasks (of 120)')
    ax.set_ylim(0, cnt.max() * 1.18); clean(ax, 'y')
    ax.set_title('Graph planner picks $N^*$ per task', loc='left', color=INK2)
    flabel(fig, 'a', .012, .985)

    axb = fig.add_subplot(gs[0, 1])                                  # b: N* against the number of targets
    mv = sorted(set(m)); bottom = np.zeros(len(mv))
    for ki, k in enumerate(sorted(set(n_star))):
        frac = np.array([np.mean(n_star[m == mm] == k) * 100 for mm in mv])
        axb.bar(np.arange(len(mv)), frac, .62, bottom=bottom, color=CL[ki % len(CL)], zorder=3, label=f'$N^*$ = {k}')
        bottom += frac
    axb.set_xticks(np.arange(len(mv))); axb.set_xticklabels([str(x) for x in mv])
    axb.set_xlabel('Targets in the task $m$'); axb.set_ylabel('Share of tasks (%)'); axb.set_ylim(0, 100)
    axb.legend(ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.02), columnspacing=1., handlelength=1.1)
    clean(axb, 'y')
    flabel(fig, 'b', .265, .985)

    axc = fig.add_subplot(gs[0, 2])                                  # c: local search against exact search
    gap = np.array([(prop[h]['configuration']['predicted']['J'] - exact[h]['configuration']['predicted']['J']) /
                    max(exact[h]['configuration']['predicted']['J'], 1e-9) * 100 for h in keys if h in exact])
    axc.hist(gap, bins=np.arange(0, 5.5, .5), color=PROPOSED, zorder=3)
    pq = S['planner_quality']
    axc.axvline(5, color='#c0392b', lw=.7, ls='--', zorder=4)
    axc.text(4.85, len(gap) * .62, 'registered\nbound 5%', ha='right', fontsize=5.6, color='#8d2b1f')
    axc.set_xlabel('Cost gap to exact search (%)'); axc.set_ylabel('Tasks'); clean(axc, 'y')
    axc.set_title(f"Within 5% on {pq['within_5pct'] * 100:.0f}% of tasks\nsame $N^*$ on "
                  f"{pq['n_agreement'] * 100:.1f}%", loc='left', color=INK2)
    flabel(fig, 'c', .515, .985)

    axd = fig.add_subplot(gs[0, 3])                                  # d: what adaptive N costs in resources
    res = {}
    for arm, lab in [('fixedN_opt', 'Fixed N = 3'), ('proposed', 'Graph-chosen $N^*$')]:
        g1, g2 = defaultdict(list), defaultdict(list)
        for h in keys:
            an = tasks[h]['anatomy_group']
            g1[an].append(runs[arm][h]['configuration']['n'])
            g2[an].append(float(np.sum(runs[arm][h]['configuration']['predicted']['cluster_time_s'])))
        res[lab] = (two_level(g1), two_level(g2))
    x = np.arange(2)
    for i, (lab, (nn, ct)) in enumerate(res.items()):
        axd.bar(x[0] + i * .3 - .15, nn[0], .28, color=[BASE, PROPOSED][i], zorder=3)
        axd.errorbar(x[0] + i * .3 - .15, nn[0], yerr=[[nn[0] - nn[1]], [nn[2] - nn[0]]], fmt='none',
                     ecolor=INK2, elinewidth=.6, capsize=1.6, zorder=4)
    ax2 = axd.twinx()
    for i, (lab, (nn, ct)) in enumerate(res.items()):
        ax2.bar(1 + i * .3 - .15, ct[0], .28, color=[BASE, PROPOSED][i], zorder=3, label=lab)
        ax2.errorbar(1 + i * .3 - .15, ct[0], yerr=[[ct[0] - ct[1]], [ct[2] - ct[0]]], fmt='none',
                     ecolor=INK2, elinewidth=.6, capsize=1.6, zorder=4)
    for i, (lab, (nn, ct)) in enumerate(res.items()):
        axd.text(i * .3 - .15, nn[0] * 1.02, f'{nn[0]:.2f}', ha='center', va='bottom', fontsize=5.6, color=INK2)
        ax2.text(1 + i * .3 - .15, ct[0] * 1.02, f'{ct[0]:.0f}', ha='center', va='bottom', fontsize=5.6, color=INK2)
    axd.axvline(.5, color=GRID, lw=.6, zorder=1)
    axd.set_xticks([.0, 1.]); axd.set_xticklabels(['Clusters used\n(left axis)', 'Cluster-seconds\n(right axis)'])
    axd.set_ylabel('Clusters per task'); ax2.set_ylabel('Deployed cluster-seconds')
    axd.set_xlim(-.45, 1.45); ax2.spines['top'].set_visible(False); clean(axd, '')
    ax2.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=1, handlelength=1.1)
    flabel(fig, 'd', .755, .985)

    write_csv(out, 'fig2_planner', ['base_task_hash', 'anatomy', 'm', 'n_star', 'cost_gap_to_exact_pct',
                                    'planning_time_s'],
              [[h, tasks[h]['task']['anatomy'], tasks[h]['task']['n_targets'], prop[h]['configuration']['n'],
                round(float((prop[h]['configuration']['predicted']['J'] - exact[h]['configuration']['predicted']['J'])
                            / max(exact[h]['configuration']['predicted']['J'], 1e-9) * 100), 3),
                round(prop[h]['configuration']['planning_time_s'], 3)] for h in keys if h in exact])
    save(fig, out, 'fig2', f"""
Fig. 2 | The global layer decides how many clusters to deploy from the vessel graph alone.
Frozen test set, 120 base tasks; source research/NMI_V3/CONFIGURATION_RESULTS/test_runs.jsonl and test_summary.json.
a, Distribution of the number of clusters N* the graph planner selects.
b, N* against the number of delivery targets m: more targets do not simply mean more clusters.
c, Cost gap of the local best-first search to the exact search over the same planning model: within the registered
5% bound on {pq['within_5pct'] * 100:.0f}% of tasks (median {pq['gap_median'] * 100:.1f}%, maximum {pq['gap_max'] * 100:.1f}%), with the same N* on {pq['n_agreement'] * 100:.1f}%.
Median planning time {pq['planning_time_s_median']['local']:.2f} s (local) and {pq['planning_time_s_median']['exact']:.2f} s (exact).
d, Resource use: the graph-chosen configuration deploys fewer clusters and fewer cluster-seconds than the best
fixed configuration. Bars are means with 95% two-level bootstrap intervals (territories, then tasks).
""")


FIGS['fig2'] = fig2


def fig3(out):
    S = json.loads((CFG / 'test_summary.json').read_text())
    labels = ['Fixed N = 3, root release', 'Fixed N = 3, random release', 'Fixed N = 3, optimised release',
              'Graph-chosen N, root release', 'Graph-chosen N, time-only cost', 'Proposed joint planning',
              'Exact reference']
    arms = [a for a, _ in GLOBAL_ARMS]
    cols = [BASE] * len(arms); cols[arms.index('proposed')] = PROPOSED; cols[arms.index('exact')] = INK
    units = ['Navigation safety: contact-free success (%)', 'Navigation success (%)',
             'Delivery time: last arrival (s)', 'Interaction conflicts: tasks with a violation (%)']
    fig = plt.figure(figsize=(W2, 104 * MM))
    gs = fig.add_gridspec(3, 2, left=.235, right=.985, top=.955, bottom=.085, wspace=.17, hspace=.62,
                          height_ratios=[1, 1, .78])
    for i, (key, _, sc) in enumerate(METRICS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        vals = [(S['arms'][a][key]['mean'], S['arms'][a][key]['lo'], S['arms'][a][key]['hi']) for a in arms]
        m = bars_with_ci(ax, labels if (i % 2) == 0 else [''] * len(arms), vals, cols, sc)
        top = max(x[2] for x in vals) * sc * 1.24 + 1e-6
        for y, (v, t) in enumerate(zip(m, [x[2] * sc for x in vals])):
            ax.text(t + top * .02, y, f'{v:.1f}', va='center', fontsize=5.5, color=INK2)
        ax.set_xlim(0, top); ax.set_xlabel(units[i]); clean(ax, 'x')
        flabel(fig, 'abcd'[i], .012 + (i % 2) * .395, .995 - (i // 2) * .345)

    pp = [('H1', 'success', 'Navigation success'), ('H4', 'safe_success', 'Navigation safety'),
          ('H3', 'conflict', 'Interaction conflicts')]
    pr = S['paired_vs_reference']['proposed']

    def forest(ax, items, scale, xlabel, xlim):
        for i, (hid, key, lab) in enumerate(items):
            d = pr[key]
            ax.plot([d['lo'] * scale, d['hi'] * scale], [i, i], color=INK2, lw=1., solid_capstyle='round', zorder=3)
            ax.plot(d['diff'] * scale, i, 'o', ms=4.2, mfc=PROPOSED, mec='white', mew=.5, zorder=4)
            v = S['verdicts'][hid]
            ax.text(d['diff'] * scale, i - .34, f"{d['diff'] * scale:+.1f} "
                    f"[{d['lo'] * scale:+.1f}, {d['hi'] * scale:+.1f}] · {v['verdict'] if isinstance(v, dict) else v}",
                    va='center', ha='center', fontsize=5.5, color=INK2, zorder=5)
        ax.axvline(0, color='#c0392b', lw=.7, ls='--', zorder=2)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([f'{h} · {l}' for h, _, l in items])
        ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_xlim(*xlim); clean(ax, 'x')

    axe = fig.add_subplot(gs[2, 0])
    forest(axe, pp, 100., 'Paired difference (percentage points)', (-45, 55))
    axe.set_ylim(2.6, -.7)
    axf = fig.add_subplot(gs[2, 1])
    forest(axf, [('H2', 'T_last_deadline_scored_s', 'Delivery time')], 1., 'Paired difference (s)', (-95, 20))
    axf.set_ylim(.55, -.75)
    axe.set_title('Pre-registered paired comparisons: proposed joint planning − fixed N = 3 with root release',
                  loc='left', color=INK, fontsize=6.4, fontweight='bold')
    flabel(fig, 'e', .012, .235)
    flabel(fig, 'f', .60, .235)
    write_csv(out, 'fig3_arms', ['arm'] + [k for k, _, _ in METRICS],
              [[a] + [round(S['arms'][a][k]['mean'], 4) for k, _, _ in METRICS] for a in arms])
    save(fig, out, 'fig3', """
Fig. 3 | What graph-based configuration buys on the four navigation metrics.
Frozen test set, 120 base tasks, one execution per task and arm, identical local controller and safety layer in
every arm; source research/NMI_V3/CONFIGURATION_RESULTS/test_summary.json.
a-d, Navigation safety, navigation success, delivery time and interaction-conflict rate across the configuration
arms. Bars are means with 95% two-level bootstrap intervals (resampling territories, then tasks within territory).
e,f, Pre-registered paired comparisons of the proposed joint planning against the conventional fixed configuration
with root release (H1-H4, registered in research/NMI_V3/EXPERIMENT_PLAN.md before the run) with their verdicts.
Release-point optimisation is the dominant element: against the best fixed N with optimised release every
comparison is inconclusive (research/NMI_V3/CONFIGURATION_RESULTS/REPORT.md).
""")


FIGS['fig3'] = fig3


def fig4(out):
    g = load_runs(CFG / 'test_runs.jsonl')
    C = json.loads((CRD / 'test_summary.json').read_text())
    keys = sorted(g['proposed'])
    labs = [l for _, l in COORD_ARMS]
    cols = [BASE] * len(labs); cols[-1] = PROPOSED
    y = np.arange(len(labs))
    fig = plt.figure(figsize=(W2, 96 * MM))
    gs = fig.add_gridspec(2, 2, left=.165, right=.985, top=.90, bottom=.075, wspace=.40, hspace=.50)

    ax = fig.add_subplot(gs[0, 0])                                   # a: release optimisation removes conflicts
    v_root = np.array([val(g['fixedN_root'][h], 'spacing_violation_pair_s') for h in keys])
    v_prop = np.array([val(g['proposed'][h], 'spacing_violation_pair_s') for h in keys])
    sel = np.argsort(-v_root)[:int((v_root > 0).sum())]
    x = np.arange(len(sel))
    ax.bar(x, v_root[sel], .78, color=BASE, zorder=3,
           label=f'Root release ({int((v_root > 0).sum())}/120)')
    ax.bar(x, v_prop[sel], .78, color=PROPOSED, zorder=4,
           label=f'Proposed ({int((v_prop > 0).sum())}/120)')
    ax.set_xlabel('Tasks that violate the threshold, sorted'); ax.set_ylabel('Time in violation (pair·s)')
    ax.set_yscale('symlog', linthresh=1.); ax.set_yticks([0, 1, 10, 100])
    ax.set_yticklabels(['0', '1', '10', '100'])
    ax.set_xlim(-.8, len(sel) - .2); clean(ax, 'y')
    ax.legend(loc='upper right', handlelength=.8, borderaxespad=.1, fontsize=5.5, handletextpad=.4)
    ax.set_title('Global layer: choosing where to release', loc='left', color=INK2)
    flabel(fig, 'a', .012, .985)

    axb = fig.add_subplot(gs[0, 1])                                  # b: nothing left to coordinate
    tl = [cell(C, 'ordinary', a, 'T_last_deadline_scored_s') for a, _ in COORD_ARMS]
    axb.barh(y, [cell(C, 'ordinary', a, 'conflict')[0] * 100 for a, _ in COORD_ARMS], .6, color=cols, zorder=3)
    axb.set_yticks(y); axb.set_yticklabels(labs); axb.invert_yaxis()
    axb.set_xlim(0, 1.); axb.set_xticks([0, .5, 1.])
    axb.set_xlabel('Interaction conflicts (% of 120 tasks)'); clean(axb, 'x')
    for i, t in enumerate(tl):
        axb.text(.03, i, f'0 tasks · delivery time {t[0]:.1f} s', va='center', fontsize=5.7, color=INK2)
    axb.set_title('Execution coordination on the planner\'s own configurations', loc='left', color=INK2)
    flabel(fig, 'b', .49, .985)

    axc = fig.add_subplot(gs[1, 0])                                  # c: conventional configuration, conflicts
    conf_s = [cell(C, 'shared', a, 'conflict') for a, _ in COORD_ARMS]
    bars_with_ci(axc, labs, conf_s, cols, 100.)
    axc.set_xlabel('Interaction conflicts (% of 120 tasks)'); axc.set_xlim(0, 36); clean(axc, 'x')
    pr = C['paired']['shared|proposed-tpg']['conflict']
    axc.set_title(f"Conventional fixed root release: conflicts\ngate − order {pr['diff'] * 100:+.1f} pp "
                  f"[{pr['lo'] * 100:+.1f}, {pr['hi'] * 100:+.1f}], p = {pr['mcnemar_p']:.3f} → inconclusive",
                  loc='left', color=INK2, fontsize=6.2)
    flabel(fig, 'c', .012, .47)

    axd = fig.add_subplot(gs[1, 1])                                  # d: ... and time spent in violation
    viol_s = [cell(C, 'shared', a, 'spacing_violation_pair_s') for a, _ in COORD_ARMS]
    bars_with_ci(axd, [''] * len(labs), viol_s, cols, 1.)
    axd.set_xlabel('Time in violation (pair·s per task)'); clean(axd, 'x')
    axd.set_xlim(0, max(v[2] for v in viol_s) * 1.1)
    axd.set_title('... and time spent inside the threshold', loc='left', color=INK2)
    flabel(fig, 'd', .49, .47)

    write_csv(out, 'fig4_coordination', ['source', 'arm', 'conflict_pct', 'violation_pair_s', 'T_last_s'],
              [[src, a, round(cell(C, src, a, 'conflict')[0] * 100, 2),
                round(cell(C, src, a, 'spacing_violation_pair_s')[0], 3),
                round(cell(C, src, a, 'T_last_deadline_scored_s')[0], 1)]
               for src in ('ordinary', 'shared') for a, _ in COORD_ARMS])
    save(fig, out, 'fig4', f"""
Fig. 4 | Interaction conflicts are removed by the global layer, not by execution-time coordination.
a, Per-task time spent closer than d_safe = 2 mm on the frozen test set (120 tasks, log-like symmetric scale): the
conventional fixed configuration with root release violates the threshold in {int((v_root > 0).sum())} tasks, the graph-planned
configuration in {int((v_prop > 0).sum())} (research/NMI_V3/CONFIGURATION_RESULTS/test_runs.jsonl).
b, Phase C, the same 120 tasks executed on the planner's own configurations under six coordination layers: not one
task has a violation under any layer, including no coordination at all; the layers differ only in mission time.
c,d, Phase C on the conventional fixed root-release configuration. No coordination, passage order (TPG), switchable
TPG, continuous-time precedence search and progress-aware switching are identical on every metric of all 120 tasks;
only the proposed spacing gate changes the outcome. The reduction is significant task by task but the registered
territory-level interval includes zero, so the pre-registered hypothesis stays inconclusive
(research/NMI_V3/COORDINATION_RESULTS/TEST_REPORT.md). Bars are means with 95% two-level bootstrap intervals.
""")


FIGS['fig4'] = fig4


PILOT = [('v1', 'validation_pilot.jsonl', 'proposed', 'Hold while heading at a\nclose cluster (first design)'),
         ('v2/v3', 'validation_pilot_headway_v3.jsonl', 'proposed', '+ closing test, no queue\nbehind a held cluster'),
         ('v4', 'validation_pilot_headway_v4.jsonl', 'proposed', '+ unconditional hold inside\nthe threshold'),
         ('v5/v6', 'validation_pilot_headway_v6.jsonl', 'proposed', '+ engagement memory\n(cap and swap fire)'),
         ('v7', 'validation_pilot_headway_v7.jsonl', 'proposed', '+ give up after one swap\n(frozen design)')]


def pilot_cells(source):
    out = []
    for tag, f, arm, desc in PILOT:
        rows = [json.loads(l) for l in (CRD / f).read_text().splitlines()]
        rows = [r for r in rows if 'error' not in r and r['source'] == source and r['arm'] == arm]
        if not rows:
            continue
        out.append((tag, desc, np.mean([r['executed']['success'] for r in rows]) * 100,
                    np.mean([r['executed']['tpg_hold_robot_s'] for r in rows]),
                    np.mean([r['executed']['spacing_violation_pair_s'] for r in rows]),
                    np.mean([r['executed']['T_last_deadline_scored_s'] for r in rows]),
                    np.mean([r['executed']['deadlock'] for r in rows]) * 100))
    return out


def fig5(out):
    C = json.loads((CRD / 'test_summary.json').read_text())
    fig = plt.figure(figsize=(W2, 104 * MM))
    gs = fig.add_gridspec(2, 2, left=.075, right=.985, top=.92, bottom=.085, wspace=.30, hspace=.42,
                          height_ratios=[.92, 1])

    ax = fig.add_subplot(gs[0, 0]); ax.axis('off')                   # a: the rule
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((.02, .62), .96, .3, boxstyle='round,pad=0.006,rounding_size=0.02',
                                fc='#fdecea', ec='#e6b3aa', lw=.5, zorder=1))
    ax.add_patch(FancyBboxPatch((.02, .33), .96, .26, boxstyle='round,pad=0.006,rounding_size=0.02',
                                fc='#fef5e3', ec='#e8d3a6', lw=.5, zorder=1))
    ax.add_patch(FancyBboxPatch((.02, .04), .96, .26, boxstyle='round,pad=0.006,rounding_size=0.02',
                                fc='#eef3f9', ec='#c9d6e6', lw=.5, zorder=1))
    ax.text(.05, .885, 'Separation below $d_{safe}$ = 2 mm — magnetic interference', fontsize=6.2, color='#8d2b1f',
            va='top', fontweight='bold')
    ax.text(.05, .80, 'Hold the follower and keep holding until the pair is clear of 2.8 mm.\n'
                      'Follower = later release for head-on pairs, otherwise the cluster\nbehind in the corridor.',
            fontsize=5.8, color=INK2, va='top')
    ax.text(.05, .555, 'Separation 2.0-2.8 mm — advisory band', fontsize=6.2, color='#8a5f12', va='top',
            fontweight='bold')
    ax.text(.05, .475, 'Hold only while the pair is still closing, and never behind a cluster\n'
                       'that is itself held or parked after its last delivery.', fontsize=5.8, color=INK2, va='top')
    ax.text(.05, .265, 'Any hold lasts at most 5 s', fontsize=6.2, color='#2a5d9e', va='top', fontweight='bold')
    ax.text(.05, .185, 'First cap: the right of way changes hands. Second cap before the pair\n'
                       'has separated: holding is not working, leave the pair to the spacing\n'
                       'shield for 20 s.', fontsize=5.8, color=INK2, va='top')
    ax.set_title('The spacing gate a passage-order plan cannot express', loc='left', color=INK2)
    flabel(fig, 'a', .012, .985)

    axb = fig.add_subplot(gs[0, 1])                                  # b: why each guard is needed
    cr, sh = pilot_cells('crossing'), pilot_cells('shared')
    xt = np.arange(len(cr))
    axb.plot(xt, [c[2] for c in cr], '-o', ms=3.4, lw=1., color=CL[1], label='Success, crossing configurations')
    axb.plot(xt, [c[2] for c in sh], '-o', ms=3.4, lw=1., color=CL[0], label='Success, shared-trunk configurations')
    axb.set_ylabel('Navigation success (%)'); axb.set_ylim(0, 80)
    ax2 = axb.twinx()
    ax2.bar(xt, [c[3] for c in cr], .4, color=CL[1], alpha=.28, zorder=1, label='Holding, crossing (right axis)')
    ax2.set_ylabel('Holding per task (robot·s)'); ax2.spines['top'].set_visible(False)
    axb.set_xticks(xt); axb.set_xticklabels([c[0] for c in cr])
    axb.set_xlabel('Design iteration on the validation set')
    h1, l1 = axb.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, loc='lower center', bbox_to_anchor=(.5, 1.03), ncol=1, handlelength=1.2,
               labelspacing=.25)
    clean(axb, 'y')
    flabel(fig, 'b', .515, .985)

    axc = fig.add_subplot(gs[1, 0])                                  # c: the livelock signature
    v1 = {json.loads(l)['base_task_hash']: json.loads(l) for l in (CRD / 'validation_pilot.jsonl').read_text().splitlines()
          if 'error' not in l and json.loads(l)['source'] == 'crossing' and json.loads(l)['arm'] == 'proposed'}
    v7 = {json.loads(l)['base_task_hash']: json.loads(l) for l in
          (CRD / 'validation_pilot_headway_v7.jsonl').read_text().splitlines()
          if 'error' not in l and json.loads(l)['source'] == 'crossing'}
    for d, col, lab in [(v1, CL[1], 'First design'), (v7, PROPOSED, 'Frozen design')]:
        hs = [r['executed']['tpg_hold_robot_s'] for r in d.values()]
        ts = [r['executed']['T_last_deadline_scored_s'] for r in d.values()]
        axc.plot(hs, ts, 'o', ms=3.4, mfc=col, mec='white', mew=.4, alpha=.9, label=lab, zorder=3)
    axc.axhline(300, color='#c0392b', lw=.7, ls='--', zorder=2)
    axc.text(axc.get_xlim()[1] * .98, 297, 'deadline', ha='right', va='top', fontsize=5.6, color='#8d2b1f')
    axc.set_xlabel('Holding per task (robot·s)'); axc.set_ylabel('Delivery time (s)')
    axc.legend(loc='lower right', handlelength=1.); clean(axc, 'y')
    axc.set_title('Unbounded holding starves clusters: tasks pinned at the deadline', loc='left', color=INK2)
    flabel(fig, 'c', .012, .50)

    axd = fig.add_subplot(gs[1, 1])                                  # d: variants on the frozen test set
    items = [(a, l) for a, l in HW_ARMS]
    yy = np.arange(len(items))
    for i, (arm, lab) in enumerate(items):
        d = C['paired'][f'shared|{arm}-tpg']['conflict'] if arm != 'proposed' else C['paired']['shared|proposed-tpg']['conflict']
        axd.plot([d['lo'] * 100, d['hi'] * 100], [i, i], color=INK2, lw=1., solid_capstyle='round', zorder=3)
        axd.plot(d['diff'] * 100, i, 'o', ms=4.2, mfc=PROPOSED if arm == 'proposed' else BASE, mec='white',
                 mew=.5, zorder=4)
        axd.text(d['hi'] * 100 + 1.2, i, f"{d['diff'] * 100:+.1f} [{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}]"
                 f"  p = {d['mcnemar_p']:.3f}", va='center', fontsize=5.6, color=INK2)
    axd.axvline(0, color='#c0392b', lw=.7, ls='--', zorder=2)
    axd.axvline(-5, color='#b07b1e', lw=.7, ls=':', zorder=2)
    axd.set_ylim(3.62, -.62)
    axd.text(-5, 3.5, 'registered effect −5 pp', fontsize=5.5, color='#8a5f12', ha='center', va='bottom')
    axd.set_yticks(yy); axd.set_yticklabels([l for _, l in items]); axd.invert_yaxis()
    axd.set_xlim(-26, 26); axd.set_xlabel('Interaction conflicts vs passage order (pp, 95% CI)')
    clean(axd, 'x')
    axd.set_title('Frozen test set, fixed root release', loc='left', color=INK2)
    flabel(fig, 'd', .515, .50)

    write_csv(out, 'fig5_pilot', ['iteration', 'source', 'success_pct', 'hold_robot_s', 'violation_pair_s',
                                  'T_last_s', 'deadlock_pct'],
              [[c[0], src] + [round(x, 3) for x in c[2:]] for src, cs in (('crossing', cr), ('shared', sh)) for c in cs])
    save(fig, out, 'fig5', """
Fig. 5 | The local spacing rule: what it has to do and what breaks without each guard.
a, The rule the global passage-order plan cannot express: a temporal plan graph can stop a cluster only before a
conflict zone, so clusters that share a corridor from their release point on are never gated.
b, Seven design iterations on the 45-task validation set (research/NMI_V3/COORDINATION_RESULTS/REPORT.md). The first
design holds a cluster whenever its command points at a close neighbour; on configurations built to maximise shared
route segments it holds for 135 robot-seconds per task and loses more than half the successes. Each later iteration
adds one guard.
c, The livelock signature on those configurations: under the first design the holding time grows until tasks sit at
the 300 s deadline; the frozen design holds an order of magnitude less and no task is pinned.
d, The frozen test set (120 tasks, conventional fixed root release): paired conflict reduction against passage-order
coordination for the frozen gate and its three single-guard ablations, with exact McNemar p values. The two
aggressive variants reach the registered effect; the frozen design, chosen on an adversarial validation condition,
does not (research/NMI_V3/COORDINATION_RESULTS/TEST_REPORT.md).
""")


FIGS['fig5'] = fig5


def fig6(out):
    B = json.loads((CFG / 'test_summary.json').read_text())
    C = json.loads((CRD / 'test_summary.json').read_text())
    asm = json.loads((ROOT / 'configs/v3/assumptions.json').read_text())
    fig = plt.figure(figsize=(W2, 100 * MM))
    gs = fig.add_gridspec(2, 2, left=.055, right=.985, top=.90, bottom=.06, wspace=.22, hspace=.40,
                          height_ratios=[1, .95])

    ax = fig.add_subplot(gs[0, 0])                                   # a: verdict matrix
    layers = ['Global layer\n(how many clusters,\nwhere released)', 'Execution coordination\n(passage order,\nspacing gate)',
              'Learned local\nnavigation policy', 'Magnetic platform\nvalidation']
    mets = ['Navigation\nsafety', 'Navigation\nsuccess', 'Delivery\ntime', 'Interaction\nconflicts']
    V = [['PASS', 'PASS', 'PASS', 'PASS'],
         ['NO COST', 'NO COST', 'NO COST', 'INCONCL.'],
         ['NOT RUN'] * 4,
         ['NOT RUN'] * 4]
    CMAP = {'PASS': '#1baf7a', 'NO COST': '#9ec6ea', 'INCONCL.': '#f0c04a', 'NOT RUN': '#dfe3e9'}
    for i, row in enumerate(V):
        for j, v in enumerate(row):
            ax.add_patch(FancyBboxPatch((j, -i), .92, .9, boxstyle='round,pad=0.01,rounding_size=0.06',
                                        fc=CMAP[v], ec='white', lw=.8, zorder=2))
            ax.text(j + .46, -i + .45, v, ha='center', va='center', fontsize=5.6, zorder=3,
                    color='white' if v == 'PASS' else INK)
    ax.set_xlim(-.05, 4.); ax.set_ylim(-3.1, 1.25)
    ax.set_xticks([j + .46 for j in range(4)]); ax.set_xticklabels(mets, fontsize=5.8)
    ax.set_yticks([-i + .45 for i in range(4)]); ax.set_yticklabels(layers, fontsize=5.8)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    flabel(fig, 'a', .012, .985)
    ftitle(fig, 'Established on the frozen test sets', .075, .995)

    axb = fig.add_subplot(gs[0, 1]); axb.axis('off')                 # b: registered hypotheses
    axb.set_xlim(0, 1); axb.set_ylim(0, 1)
    rows = [('H1', 'Navigation success vs fixed N = 3, root', f"{B['paired_vs_reference']['proposed']['success']['diff'] * 100:+.1f} pp", 'PASS'),
            ('H4', 'Navigation safety, same comparison', f"{B['paired_vs_reference']['proposed']['safe_success']['diff'] * 100:+.1f} pp", 'PASS'),
            ('H2', 'Delivery time, same comparison', f"{B['paired_vs_reference']['proposed']['T_last_deadline_scored_s']['diff']:+.1f} s", 'PASS'),
            ('H3', 'Interaction conflicts, same comparison', f"{B['paired_vs_reference']['proposed']['conflict']['diff'] * 100:+.1f} pp", 'PASS'),
            ('H5', 'Local search within 5% of exact', f"{B['planner_quality']['within_5pct'] * 100:.0f}% of tasks", 'PASS'),
            ('HC1', 'Conflicts, gate vs passage order', f"{C['hypotheses']['shared']['HC1']['diff'] * 100:+.1f} pp", 'INCONCL.'),
            ('HC2', 'Time in violation, same comparison', f"{C['hypotheses']['shared']['HC2']['diff']:+.2f} pair·s", 'INCONCL.'),
            ('HC3', 'Delivery time, non-inferiority (+10 s)', f"{C['hypotheses']['shared']['HC3']['diff']:+.1f} s", 'PASS'),
            ('HC4', 'Navigation success, non-inferiority (−5 pp)', f"{C['hypotheses']['shared']['HC4']['diff'] * 100:+.1f} pp", 'PASS'),
            ('HC5', 'Station keeping vs zero-command hold', 'too few tasks', 'INCONCL.')]
    axb.text(0, 1.0, 'Pre-registered hypotheses and verdicts', fontsize=6.6, color=INK, va='top', fontweight='bold')
    for i, (hid, lab, eff, verd) in enumerate(rows):
        yy = .915 - i * .092
        axb.text(0, yy, hid, fontsize=5.8, color=INK, va='top', fontweight='bold')
        axb.text(.075, yy, lab, fontsize=5.6, color=INK2, va='top')
        axb.text(.80, yy, eff, fontsize=5.6, color=INK, va='top', ha='right')
        axb.text(.82, yy, verd, fontsize=5.6, va='top',
                 color='#13865e' if verd == 'PASS' else '#9a7414', fontweight='bold')
    flabel(fig, 'b', .515, .985)

    axc = fig.add_subplot(gs[1, 0]); axc.axis('off')                 # c: registered assumptions
    axc.set_xlim(0, 1); axc.set_ylim(0, 1)
    items = [('Interference threshold $d_{safe}$', '2 mm centre distance', 'assumption, unmeasured'),
             ('Clusters available $n_{max}$', '4', 'assumption'),
             ('Catheter advance speed', '2 mm/s', 'assumption (sets release)'),
             ('Release interval', '3 s', 'assumption'),
             ('Patient-level variation s', '0.75 in every run', 'registered'),
             ('Mission deadline', '300 s from insertion', 'registered'),
             ('Image sensing latency', '1 control step', 'registered'),
             ('Dynamic obstacles', '8 per scene', 'registered')]
    axc.text(0, 1.0, 'What is assumed, not measured', fontsize=6.6, color=INK, va='top', fontweight='bold')
    for i, (k, v, note) in enumerate(items):
        yy = .90 - i * .112
        axc.text(0, yy, k, fontsize=5.8, color=INK, va='top')
        axc.text(.44, yy, v, fontsize=5.7, color=INK2, va='top')
        axc.text(.74, yy, note, fontsize=5.4, color=INK3, va='top')
    axc.text(0, .90 - len(items) * .112 - .02,
             f"Source: configs/v3/assumptions.json (version {asm.get('version', 'n/a')}); every number in this figure set\n"
             f"comes from a frozen task set with the arms and hypotheses registered before the run.",
             fontsize=5.5, color=INK3, va='top')
    flabel(fig, 'c', .012, .475)

    axd = fig.add_subplot(gs[1, 1]); axd.axis('off')                 # d: what is not established
    axd.set_xlim(0, 1); axd.set_ylim(0, 1)
    nots = [('Learned local navigation', 'Policy and interface built and tested (one policy for 1-4 clusters, '
             'classical controller inside its action set); no training or comparison run.'),
            ('Coordination benefit', 'Conflicts fall task by task on conventional configurations '
             '(McNemar p = 0.041) but the registered interval includes zero.'),
            ('Magnetic interference', 'That 2 mm prevents interference, and that a cluster can be held, '
             'are assumptions. No platform data.'),
            ('Drug delivery', 'Target arrival is a proxy. Release, dose and lysis are not modelled.')]
    axd.text(0, 1.0, 'What is not established', fontsize=6.6, color=INK, va='top', fontweight='bold')
    for i, (k, v) in enumerate(nots):
        yy = .90 - i * .235
        axd.add_patch(FancyBboxPatch((0, yy - .205), 1, .215, boxstyle='round,pad=0.004,rounding_size=0.015',
                                     fc='#f4f6f9', ec='none', zorder=1))
        axd.text(.015, yy - .015, k, fontsize=5.9, color=INK, va='top', fontweight='bold', zorder=3)
        import textwrap
        axd.text(.015, yy - .072, '\n'.join(textwrap.wrap(v, 62)), fontsize=5.4, color=INK2, va='top', zorder=3)
    flabel(fig, 'd', .515, .475)

    save(fig, out, 'fig6', """
Fig. 6 | Evidence status of the hierarchy.
a, What each layer establishes on the four metrics. PASS, the pre-registered hypothesis passed on the frozen test
set; NO COST, non-inferiority passed (the layer does not degrade the metric) without a demonstrated gain;
INCONCLUSIVE, the registered interval includes zero; NOT RUN, no experiment exists.
b, Every pre-registered hypothesis with its effect size and verdict (research/NMI_V3/EXPERIMENT_PLAN.md,
CONFIGURATION_RESULTS/REPORT.md, COORDINATION_RESULTS/TEST_REPORT.md).
c, The quantities that are assumed rather than measured, with their registered values.
d, What the figure set does not support.
""")


FIGS['fig6'] = fig6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path.home() / '桌面/VRL_NMI_figures_v4')
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ([x for x in a.only.split(',') if x] or list(FIGS)):
        FIGS[name](a.out)
        print('wrote', name, flush=True)


if __name__ == '__main__':
    main()
