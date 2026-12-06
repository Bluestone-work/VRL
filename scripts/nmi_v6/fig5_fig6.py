"""Generate Nature Machine Intelligence Fig. 5 and Fig. 6."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
import numpy as np

from scripts.nmi_v6.fig3_fig4 import ANAT_SHORT, _draw_replay, _pair_min
from scripts.nmi_v6.style import (
    CFG_DIR,
    CRD_DIR,
    C_AMBER,
    C_BLUE,
    C_CORAL,
    C_CRIMSON,
    C_GRID,
    C_INK,
    C_INK2,
    C_INK3,
    C_PURPLE,
    C_RULE,
    C_SKY,
    C_SPINE,
    C_TARGET,
    C_TEAL,
    C_VESSEL,
    C_VESSEL_EDGE,
    CLUSTER_COLORS,
    F_AMBER,
    F_BLUE,
    F_CORAL,
    F_GRAY,
    F_LIGHT,
    F_TEAL,
    add_ax,
    arrow,
    boot_ci,
    draw_vessel_tree,
    hrule,
    load_cached_trace,
    load_v3_runs,
    load_v3_tasks,
    new_page,
    panel_header,
    principal_plane,
    rbox,
    save_figure,
    scene_and_graph,
    write_csv,
)


def _spans(mask, tt, dt):
    out, k = [], 0
    while k < len(mask):
        if mask[k]:
            j = k
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((float(tt[k]), float(tt[j] - tt[k] + dt)))
            k = j + 1
        else:
            k += 1
    return out


def build_fig5(out: Path):
    """Fig. 5 | Swarm scaling, spatiotemporal TPG coordination and safety-layer ablations."""
    runs = load_v3_runs()
    tasks = load_v3_tasks('test')
    fig, bg, H = new_page(172.0)

    # =========================================================================
    # Panel a: Matched N = 1, 2, 3 trajectories (same coronary bifurcation)
    # =========================================================================
    panel_header(bg, 'a', 'Matched task trajectories for N = 1, 2 and 3 clusters (identical targets and 300 s budget)', 2.0, 2.0)

    base_h = sorted(
        h for h, r in runs['proposed'].items()
        if tasks[h]['task']['anatomy'] == 'coronary_lm_bifurcation'
        and tasks[h]['task']['n_targets'] >= 4 and r['configuration']['n'] >= 2
    )[0]
    bt = dict(tasks[base_h]['task'])
    chosen_n = runs['proposed'][base_h]['configuration']['n']

    cw, cgap = 57.2, 2.2
    rows5a = []
    for i, n_fix in enumerate((1, 2, 3)):
        cx = 2.0 + i * (cw + cgap)
        is_opt = (n_fix == chosen_n)
        rbox(bg, cx, 8.8, cw, 33.5, fc='white', ec=C_BLUE if is_opt else C_GRID, lw=0.85 if is_opt else 0.55, r=1.2, z=1)
        cached = load_cached_trace(f'fig5a_{base_h[:12]}_N{n_fix}.json.gz')
        summ, trace, cfg = cached['summary'], cached['trace'], cached['cfg']
        sb, g = scene_and_graph(bt)
        a0, a1 = principal_plane(g)
        ax = add_ax(fig, H, cx + 1.0, 9.8, 31.2, 25.4, spines=False, grid=None)
        _draw_replay(ax, g, sb, trace, cfg, a0, a1, lw=1.3)
        nt = len(sb.targets)
        sb.probe.close()

        got = int(round(summ['target_coverage'] * nt))
        verdict = 'All reached' if summ['success'] else 'Timeout'
        vcol = C_TEAL if summ['success'] else C_CRIMSON
        bg.text(cx + 33.8, 11.2, verdict, fontsize=5.1, fontweight='bold', color=vcol, va='top', zorder=5)
        info = (
            f"Targets: {got}/{nt}\n"
            f"T_last: {summ['T_last_deadline_scored_s']:.0f} s\n"
            f"Contact: {summ['wall_contact_robot_s']:.1f} s\n"
            f"Viol.: {summ['spacing_violation_pair_s']:.1f} pair·s\n"
            f"TPG hold: {summ['tpg_hold_robot_s']:.0f} s"
        )
        bg.text(cx + 33.8, 15.6, info, fontsize=4.35, color=C_INK2, va='top', linespacing=1.35, zorder=5)

        rbox(bg, cx + 0.8, 36.6, cw - 1.6, 4.8, fc=F_BLUE if is_opt else F_LIGHT, ec='none', r=0.6, z=2)
        bg.text(cx + 2.4, 39.0, f'N = {n_fix}', fontsize=5.2, fontweight='bold',
                color=C_BLUE if is_opt else C_INK, va='center', zorder=5)
        if is_opt:
            bg.text(cx + cw - 2.4, 39.0, 'Planner-selected N*', fontsize=4.6, fontweight='bold',
                    color=C_BLUE, ha='right', va='center', zorder=5)
        rows5a.append([n_fix, summ['success'], summ['safe_success'], summ['target_coverage'],
                       summ['T_last_deadline_scored_s'], summ['wall_contact_robot_s'],
                       summ['spacing_violation_pair_s'], summ['tpg_hold_robot_s']])

    write_csv(out, 'fig5a_n_replay', ['n_fixed', 'success', 'safe_success', 'target_coverage',
                                      'T_last_s', 'wall_contact', 'violation_pair_s', 'hold_robot_s'], rows5a)

    hrule(bg, 2.0, 178.0, 44.8)

    # =========================================================================
    # Panel b: Aligned TPG timeline (left) + Bifurcation conflict snapshot (right)
    # =========================================================================
    panel_header(bg, 'b', 'Aligned TPG passage authorization, safety-layer rewrites and bifurcation snapshot', 2.0, 47.0)

    cand = [
        h for h, r in runs['proposed'].items()
        if r['configuration']['n'] >= 2 and r['executed']['success'] and r['executed']['tpg_hold_robot_s'] > 0
    ]
    pick5b = min(cand, key=lambda h: runs['proposed'][h]['executed']['min_inter_cluster_distance_mm'])
    cached5b = load_cached_trace(f'fig4b_{pick5b[:16]}.json.gz')
    trace = cached5b['trace']
    tt = np.array([f['t'] for f in trace])
    act = np.asarray([f['active'] for f in trace], dtype=bool)
    hold = np.asarray([f['hold'] for f in trace], dtype=bool)
    shield = np.asarray([f['shield'] for f in trace], dtype=bool)
    wrw = np.asarray([f['wall_rw'] for f in trace], dtype=bool)
    parked = np.asarray([f['parked'] for f in trace], dtype=bool)[:, :act.shape[1]]
    n_cl = act.shape[1]
    dt = float(np.median(np.diff(tt)))
    dmin, _ = _pair_min(trace)
    k1 = int(np.nanargmin(dmin))

    # Left: Gantt timeline card
    rbox(bg, 2.0, 53.5, 117.0, 51.0, fc='white', ec=C_GRID, lw=0.55, r=1.2, z=1)
    # Inline legend across top of Gantt card
    leg_b = [
        (4.2, '#D1D5DB', 'Wait / TPG hold'),
        (30.5, C_BLUE, 'Authorized pass'),
        (58.5, C_CORAL, 'Spacing shield'),
        (86.5, C_INK, 'Wall projection'),
    ]
    for lx, col, lab in leg_b:
        rbox(bg, lx, 55.6, 3.2, 2.2, fc=col, ec='none', r=0.3, z=4)
        bg.text(lx + 4.3, 56.7, lab, fontsize=4.6, color=C_INK2, va='center', zorder=5)

    axg = add_ax(fig, H, 16.5, 62.0, 95.5, 32.5, spines=True, grid=None)
    stats_b = []
    for c in range(n_cl):
        y = n_cl - 1 - c
        wait = (hold[:, c] & act[:, c]) | (parked[:, c] & ~act[:, c])
        go = act[:, c] & ~hold[:, c]
        sh = act[:, c] & shield[:, c]
        wp = act[:, c] & wrw[:, c]
        axg.broken_barh(_spans(wait, tt, dt), (y - 0.30, 0.60), fc='#D1D5DB', ec='none', zorder=2)
        axg.broken_barh(_spans(go, tt, dt), (y - 0.30, 0.60), fc=C_BLUE, ec='none', zorder=3)
        axg.broken_barh(_spans(wp, tt, dt), (y - 0.38, 0.08), fc=C_INK, ec='none', zorder=4)
        axg.broken_barh(_spans(sh, tt, dt), (y - 0.14, 0.28), fc=C_CORAL, ec='none', zorder=5)
        stats_b.append([c + 1, float(wait.sum() * dt), float(go.sum() * dt), float(sh.sum() * dt), float(wp.sum() * dt)])

    axg.axvline(tt[k1], color=C_CRIMSON, lw=0.7, ls='--', zorder=6)
    axg.text(tt[k1] + 2.0, n_cl - 0.42, f'Closest approach (t = {tt[k1]:.1f} s)',
             fontsize=4.6, fontweight='bold', color=C_CRIMSON, va='bottom', ha='left')
    axg.set_yticks(range(n_cl))
    axg.set_yticklabels([f'Cluster {c + 1}' for c in range(n_cl)][::-1], fontsize=5.1, color=C_INK)
    axg.set_xlim(0.0, float(tt[-1]))
    axg.set_xticks([0, 50, 100, 150, 200])
    axg.set_ylim(-0.55, n_cl - 0.30)
    axg.spines['left'].set_visible(False)
    axg.tick_params(axis='y', length=0)
    axg.set_xlabel('Time (s)', fontsize=5.3, labelpad=1.8)
    write_csv(out, 'fig5b_timeline', ['cluster', 'wait_s', 'pass_s', 'shield_rewrite_s', 'wall_projection_s'], stats_b)

    # Right: Bifurcation conflict snapshot
    rbox(bg, 121.5, 53.5, 56.5, 51.0, fc='white', ec=C_GRID, lw=0.55, r=1.2, z=1)
    bg.text(123.5, 55.2, 'Bifurcation conflict snapshot', fontsize=5.4, fontweight='bold', color=C_INK, va='top', zorder=5)

    ev = np.flatnonzero((shield & act).any(1))
    kk = int(ev[np.argmin(np.abs(tt[ev] - tt[k1]))]) if len(ev) else k1
    sb, g = scene_and_graph(tasks[pick5b]['task'])
    a0, a1 = principal_plane(g)
    pos = np.asarray([f['pos'] for f in trace])
    cmd = np.asarray([f['cmd'] for f in trace])

    ax_sn = add_ax(fig, H, 122.8, 60.0, 53.9, 34.0, spines=False, grid=None)
    draw_vessel_tree(ax_sn, g, a0, a1, lw_scale=4.4, z=1)
    max_cmd = max(float(np.linalg.norm(cmd[kk][act[kk]], axis=1).max()), 1e-9)
    for c in range(n_cl):
        if act[kk, c]:
            p_ = pos[kk, c]
            ax_sn.add_patch(Circle((p_[a0], p_[a1]), 1.0, fc='none', ec=CLUSTER_COLORS[c % 4],
                                   lw=0.6, ls='--', zorder=5))
            ax_sn.plot(p_[a0], p_[a1], 'o', ms=4.2, mfc=CLUSTER_COLORS[c % 4],
                       mec='#000000' if hold[kk, c] else 'white', mew=0.8 if hold[kk, c] else 0.5, zorder=7)
            v = cmd[kk, c]
            sc = 3.8 / max_cmd
            ax_sn.annotate('', xy=(p_[a0] + sc * v[a0], p_[a1] + sc * v[a1]), xytext=(p_[a0], p_[a1]),
                           arrowprops=dict(arrowstyle='-|>,head_width=0.28,head_length=0.38',
                                           color=C_CORAL if shield[kk, c] else C_INK, lw=0.95, shrinkA=0, shrinkB=0),
                           zorder=8)
    ctr = pos[kk][act[kk]].mean(0)
    ax_sn.set_xlim(ctr[a0] - 8.2, ctr[a0] + 8.2)
    ax_sn.set_ylim(ctr[a1] - 5.4, ctr[a1] + 5.4)
    ax_sn.set_aspect('equal', adjustable='box')
    # Clean 2 mm scale bar
    ax_sn.plot([ctr[a0] + 4.8, ctr[a0] + 6.8], [ctr[a1] - 4.4, ctr[a1] - 4.4], color=C_INK, lw=1.0, zorder=9)
    ax_sn.text(ctr[a0] + 5.8, ctr[a1] - 4.0, '2 mm', fontsize=4.4, ha='center', va='bottom', color=C_INK, zorder=9)
    ax_sn.axis('off')
    sb.probe.close()

    bg.text(123.5, 96.0, f't = {tt[kk]:.1f} s · arrows = executed u_exec\nOrange arrow = spacing-shield rewrite',
            fontsize=4.5, color=C_INK2, va='top', linespacing=1.32, zorder=5)

    hrule(bg, 2.0, 178.0, 107.2)

    # =========================================================================
    # Panel c: Coordination gain & safety cost vs N (left)
    # Panel d: TPG, configuration & shield ablation (right)
    # =========================================================================
    panel_header(bg, 'c', 'Coordination gain and safety cost vs. cluster count N', 2.0, 109.5)
    panel_header(bg, 'd', 'TPG, joint planning and shield ablation (n = 120)', 93.0, 109.5)

    byn = defaultdict(list)
    for h, r in runs['proposed'].items():
        byn[r['configuration']['n']].append(r['executed'])
    Ns = sorted(byn)
    cov_ci = [boot_ci([e['target_coverage'] for e in byn[k]], B=4000, seed=k) for k in Ns]
    tl_ci = [boot_ci([e['T_last_deadline_scored_s'] for e in byn[k]], B=4000, seed=k + 10) for k in Ns]
    vi_m = [float(np.mean([e['spacing_violation_pair_s'] for e in byn[k]])) for k in Ns]

    axc = add_ax(fig, H, 13.0, 118.5, 64.5, 38.5, spines=True, grid='y')
    axc.errorbar(
        Ns, [c[0] * 100.0 for c in cov_ci],
        yerr=[[100.0 * (c[0] - c[1]) for c in cov_ci], [100.0 * (c[2] - c[0]) for c in cov_ci]],
        color=C_BLUE, marker='o', ms=3.5, lw=1.1, elinewidth=0.7, capsize=2.0, zorder=5,
        label='Target coverage (%)',
    )
    axc.set_ylim(60, 106)
    axc.set_yticks([60, 75, 90, 100])
    axc.set_xticks(Ns)
    axc.set_xticklabels([f'N = {k}\n(n={len(byn[k])})' for k in Ns], fontsize=4.9)
    axc.set_ylabel('Target coverage (%)', fontsize=5.6, color=C_BLUE, labelpad=2.0)
    axc.tick_params(axis='y', colors=C_BLUE)

    axc2 = axc.twinx()
    axc2.patch.set_alpha(0.0)
    axc2.spines['top'].set_visible(False)
    axc2.spines['left'].set_visible(False)
    axc2.spines['bottom'].set_visible(False)
    axc2.spines['right'].set_color(C_CORAL)
    axc2.spines['right'].set_linewidth(0.55)
    axc2.errorbar(
        [n + 0.08 for n in Ns], [c[0] for c in tl_ci],
        yerr=[[c[0] - c[1] for c in tl_ci], [c[2] - c[0] for c in tl_ci]],
        color=C_CORAL, marker='s', ms=3.2, lw=1.1, ls='--', elinewidth=0.7, capsize=2.0, zorder=5,
        label='Last arrival T_last (s)',
    )
    axc2.set_ylim(60, 290)
    axc2.set_yticks([80, 140, 200, 260])
    axc2.tick_params(labelsize=5.2, length=2.0, width=0.5, pad=1.8, colors=C_CORAL)
    axc2.set_ylabel(r'Last arrival $T_{\mathrm{last}}$ (s)', fontsize=5.6, color=C_CORAL, labelpad=2.0)

    # Combined legend inside clean top-left area
    h1, l1 = axc.get_legend_handles_labels()
    h2, l2 = axc2.get_legend_handles_labels()
    axc.legend(h1 + h2, l1 + l2, loc='lower left', fontsize=4.5, handlelength=1.4, labelspacing=0.25)

    bg.text(2.5, 165.8, 'Spacing violation = 0.00 pair·s for all N = 1–4 · Paired 3-lesion budget: 86.5 s (N=1) → 44.3 s (N=3).',
            fontsize=4.35, color=C_INK2, va='top')

    write_csv(out, 'fig5c_by_n', ['n', 'tasks', 'coverage', 'cov_lo', 'cov_hi', 'T_last', 'T_lo', 'T_hi', 'violation_pair_s'],
              [[k, len(byn[k]), *cov_ci[i], *tl_ci[i], vi_m[i]] for i, k in enumerate(Ns)])

    # Panel d: Real coordination + joint configuration ablation (n = 120)
    crd = json.loads((CRD_DIR / 'test_summary.json').read_text())['cells']
    cfg_s = json.loads((CFG_DIR / 'test_summary.json').read_text())['arms']
    ABL_ARMS = [
        ('Root\nw/o TPG', crd['shared|none'], '#94A3B8'),
        ('Root +\nTPG/HW', crd['shared|proposed'], C_SKY),
        ('Joint\nw/o TPG', cfg_s['abl_no_tpg'], '#3B82C4'),
        ('Full\nProposed', cfg_s['proposed'], C_BLUE),
        ('w/o\nshield', None, None),
    ]

    axd = add_ax(fig, H, 103.5, 118.5, 73.5, 38.5, spines=True, grid='y')
    rows5d = []
    for i, (lab, rec, col) in enumerate(ABL_ARMS):
        if rec is None:
            axd.bar(i, 66.0, width=0.58, fc=F_LIGHT, ec=C_INK3, lw=0.65, ls='--', zorder=2)
            axd.text(i, 33.0, 'Pending\n(unrun)', fontsize=4.5, fontweight='bold', color=C_INK3,
                     ha='center', va='center', zorder=5)
            continue
        ss = rec['safe_success']
        m, lo, hi = ss['mean'] * 100.0, ss['lo'] * 100.0, ss['hi'] * 100.0
        conf = rec['conflict']['mean'] * 100.0
        viol = rec['spacing_violation_pair_s']['mean']
        axd.bar(i, m, width=0.58, color=col, zorder=3, label='Safe success (%)' if i == 3 else None)
        axd.plot([i, i], [lo, hi], color=C_INK, lw=0.75, zorder=5)
        axd.text(i, hi + 1.8, f'{m:.1f}%', fontsize=4.6, ha='center', va='bottom',
                 fontweight='bold' if i == 3 else 'normal', color=C_INK)
        # Overlay conflict rate diamonds in crimson
        axd.plot(i, conf, 'D', ms=3.8, mfc=C_CRIMSON, mec='white', mew=0.45, zorder=7,
                 label='Conflict tasks (%)' if i == 0 else None)
        if conf > 0:
            axd.text(i, conf + 3.2, f'{conf:.1f}%', fontsize=4.2, ha='center', va='bottom',
                     color=C_CRIMSON, fontweight='bold')
        rows5d.append([lab.replace('\n', ' '), m, lo, hi, conf, viol])

    axd.set_xticks(range(len(ABL_ARMS)))
    axd.set_xticklabels([a[0] for a in ABL_ARMS], fontsize=4.8)
    axd.set_ylim(0, 92)
    axd.set_yticks([0, 20, 40, 60, 80])
    axd.set_ylabel('Rate (%)', fontsize=5.6, labelpad=2.0)
    axd.legend(loc='upper right', fontsize=4.5, handlelength=1.1, labelspacing=0.25)

    bg.text(93.5, 165.8, 'Shared-root TPG/headway cuts violation 1.69 → 1.06 pair·s; joint opt. eliminates conflicts (0.0%).',
            fontsize=4.35, color=C_INK2, va='top')

    write_csv(out, 'fig5d_ablation', ['variant', 'safe_success_pct', 'ci_lo', 'ci_hi', 'conflict_pct', 'violation_pair_s'], rows5d)

    caption = """
Fig. 5 | Swarm scaling, spatiotemporal TPG coordination and safety-layer ablations.
a, Illustrative replay of one multifocal coronary left-main bifurcation task (4 targets, 300 s deadline) with
cluster count fixed to N = 1, 2 or 3 under identical geometry and executor: N = 1 times out at 3/4 targets (300 s),
whereas N = 2 and the planner-selected N* = 3 deliver all 4/4 targets in 168 s and 160 s with zero spacing
violations.
b, Left: measured execution timeline of the Fig. 4b episode showing waiting/TPG hold (grey), authorized passage
(blue), spacing-shield rewrites (vermilion) and wall projections (charcoal underline), aligned to closest approach
(t = 52.2 s). Right: local bifurcation conflict snapshot at the shield-rewrite step nearest closest approach
showing 1 mm dashed safety radii and executed command vectors u_exec (orange denotes shield-rewritten cluster).
c, Target coverage (left axis, blue circles) and deadline-scored last arrival time T_last (right axis, vermilion
squares; 95% bootstrap CIs) grouped by planner-chosen N across 120 frozen test tasks, with 0.00 pair*s spacing
violation across all groups.
d, Matched ablations on the 120 frozen test tasks showing safe success (bars, 95% bootstrap CIs) and conflict-task
rate (crimson diamonds). Under shared-root release stress, TPG + headway coordination cuts conflict tasks from 20.8%
to 12.5% and spacing violation from 1.69 to 1.06 pair*s; full joint release-and-route planning raises safe success
to 62.5% with 0.0% conflict. The w/o shield slot remains open pending execution.
"""
    save_figure(fig, out, 'fig5', caption)


def _draw_micrograph_slot(fig, bg, H, x, y, w, h, top_label: str, sub_label: str,
                          scale_text: str, accent: str = C_BLUE, n_dots: int = 1,
                          waveform: str | None = None):
    """Draw a crisp, publication-ready microscopy acquisition frame with subtle channel template."""
    rbox(bg, x, y, w, h, fc='#F8FAFC', ec=C_RULE, lw=0.6, r=1.1, z=1)
    # Top clean caption band
    bg.text(x + 1.8, y + 1.6, top_label, fontsize=4.8, fontweight='bold', color=C_INK, va='top', zorder=5)

    ax = add_ax(fig, H, x + 1.0, y + 6.0, w - 2.0, h - 11.5, spines=False, grid=None)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis('off')
    # Faint phantom bifurcation outline to illustrate expected optical FOV
    ax.plot([8, 48, 92], [30, 30, 48], color='#CBD5E1', lw=6.5, solid_capstyle='round', alpha=0.55, zorder=1)
    ax.plot([48, 92], [30, 12], color='#CBD5E1', lw=5.5, solid_capstyle='round', alpha=0.55, zorder=1)
    ax.plot([8, 48, 92], [30, 30, 48], color='white', lw=4.5, solid_capstyle='round', alpha=0.85, zorder=1.5)
    ax.plot([48, 92], [30, 12], color='white', lw=3.6, solid_capstyle='round', alpha=0.85, zorder=1.5)
    # Flow arrow
    ax.annotate('', xy=(28, 30), xytext=(12, 30),
                arrowprops=dict(arrowstyle='-|>,head_width=0.2,head_length=0.28', color=C_SKY, lw=0.7), zorder=2)
    # Subtle cluster position indicators
    dot_coords = [(32, 30), (66, 39), (68, 21)][:n_dots]
    for ci, (dx, dy) in enumerate(dot_coords):
        ax.plot(dx, dy, 'o', ms=3.0, mfc=CLUSTER_COLORS[ci % 4], mec='white', mew=0.4, alpha=0.75, zorder=3)
    # Optional mini flow waveform in upper-left corner
    if waveform:
        tx = np.linspace(4, 30, 50)
        if waveform == 'weak':
            ty = np.full_like(tx, 48.0)
        elif waveform == 'strong':
            ty = np.full_like(tx, 54.0)
        else:
            ty = 47.0 + 8.0 * np.maximum(np.sin(np.linspace(0, 4 * np.pi, 50)), 0.0) ** 1.5
        ax.plot(tx, ty, color=accent, lw=0.85, zorder=4)
    # Crisp scale bar (bottom-right)
    ax.plot([72, 92], [7, 7], color=C_INK, lw=1.1, zorder=5)
    ax.text(82, 10.5, scale_text, fontsize=4.2, ha='center', va='bottom', color=C_INK, zorder=5)
    # Subtle acquisition label
    bg.text(x + w / 2.0, y + h - 2.6, sub_label, fontsize=4.3, color=C_INK3,
            ha='center', va='center', style='italic', zorder=5)


def build_fig6(out: Path):
    """Fig. 6 | In vitro magnetic actuation platform schematic, microscopy slots and pre-registered benchmark."""
    fig, bg, H = new_page(182.0)

    # =========================================================================
    # Panel a: Vector schematic of magnetic actuation rig & transparent PDMS phantom
    # =========================================================================
    panel_header(bg, 'a', 'Magnetic actuation in vitro platform and perfused vascular bifurcation phantom', 2.0, 2.0)

    # Left: Full 3-axis electromagnetic rig + pump + microscope + real-time controller schematic
    rbox(bg, 2.0, 8.8, 108.5, 45.5, fc='white', ec=C_GRID, lw=0.55, r=1.4, z=1)
    bg.text(4.2, 10.4, 'Closed-loop magnetic actuation and optical tracking rig (schematic)', fontsize=5.4,
            fontweight='bold', color=C_INK, va='top', zorder=5)

    axp = add_ax(fig, H, 3.0, 14.5, 106.5, 38.8, spines=False, grid=None)
    axp.set_xlim(0, 106.5)
    axp.set_ylim(38.8, 0)
    axp.axis('off')

    # 1. Programmable syringe / peristaltic pump (far left)
    axp.add_patch(FancyBboxPatch((1.5, 16.5), 18.0, 13.5, boxstyle='round,pad=0,rounding_size=1.2',
                                 fc=F_BLUE, ec=C_BLUE, lw=0.75, zorder=2))
    axp.text(10.5, 20.5, 'Pulsatile\npump', fontsize=5.0, fontweight='bold', ha='center', va='center', color=C_INK, zorder=4)
    axp.text(10.5, 26.8, '0.025–0.10\nmm/s', fontsize=4.2, ha='center', va='center', color=C_BLUE, zorder=4)

    # Fluidic tubing pump -> phantom + flow sensor
    axp.plot([19.5, 35.5], [23.2, 23.2], color=C_SKY, lw=1.6, zorder=2)
    axp.add_patch(FancyBboxPatch((22.5, 20.8), 9.5, 4.8, boxstyle='round,pad=0,rounding_size=0.6',
                                 fc='white', ec=C_SKY, lw=0.6, zorder=3))
    axp.text(27.25, 23.2, 'Flow\nsensor', fontsize=3.9, ha='center', va='center', color=C_INK2, zorder=4)

    # 2. 3-axis Helmholtz / electromagnetic coil assembly (center)
    cx0, cy0 = 51.0, 23.2
    # Outer Z-coil ring & X/Y side coils
    axp.add_patch(Ellipse((cx0, cy0), 27.0, 22.0, fc=F_AMBER, ec='#B45309', lw=0.95, alpha=0.55, zorder=1.5))
    axp.add_patch(Ellipse((cx0, cy0), 21.0, 16.5, fc='white', ec='#D97706', lw=0.65, ls='--', zorder=2))
    # Left/right electromagnetic coil cores
    for sx in (cx0 - 15.2, cx0 + 11.4):
        axp.add_patch(FancyBboxPatch((sx, cy0 - 5.2), 3.8, 10.4, boxstyle='round,pad=0,rounding_size=0.5',
                                     fc='#D97706', ec='#92400E', lw=0.6, alpha=0.85, zorder=3))
    # Transparent PDMS phantom inside coil workspace
    axp.add_patch(FancyBboxPatch((cx0 - 8.2, cy0 - 5.0), 16.4, 10.0, boxstyle='round,pad=0,rounding_size=0.8',
                                 fc='#EFF6FF', ec=C_BLUE, lw=0.75, zorder=4))
    axp.plot([cx0 - 6.8, cx0 - 0.8, cx0 + 6.5], [cy0, cy0, cy0 - 2.6], color=C_BLUE, lw=1.4, zorder=5)
    axp.plot([cx0 - 0.8, cx0 + 6.5], [cy0, cy0 + 2.6], color=C_BLUE, lw=1.2, zorder=5)
    axp.plot(cx0 - 3.0, cy0, 'o', ms=2.6, mfc=C_CORAL, mec='white', mew=0.3, zorder=6)
    axp.text(cx0, 36.2, '3-axis Helmholtz / gradient coil array + PDMS phantom',
             fontsize=4.6, fontweight='bold', ha='center', va='center', color=C_INK)

    # 3. Overhead optical microscope / biplane camera (top center)
    axp.add_patch(FancyBboxPatch((cx0 - 7.5, 1.2), 15.0, 7.6, boxstyle='round,pad=0,rounding_size=1.0',
                                 fc=F_GRAY, ec=C_INK2, lw=0.7, zorder=4))
    axp.text(cx0, 4.9, 'Optical camera\n(≥10 fps)', fontsize=4.5, fontweight='bold', ha='center', va='center', color=C_INK, zorder=5)
    # Optical FOV cone
    axp.add_patch(Polygon([(cx0 - 3.5, 8.8), (cx0 + 3.5, 8.8), (cx0 + 7.2, 18.2), (cx0 - 7.2, 18.2)],
                          fc=C_SKY, ec='none', alpha=0.14, zorder=2.5))

    # 4. Real-time control workstation & coil amplifiers (right)
    axp.add_patch(FancyBboxPatch((76.5, 3.0), 28.0, 12.2, boxstyle='round,pad=0,rounding_size=1.2',
                                 fc=F_TEAL, ec=C_TEAL, lw=0.75, zorder=3))
    axp.text(90.5, 7.2, 'Control workstation', fontsize=4.9, fontweight='bold', ha='center', va='center', color=C_INK)
    axp.text(90.5, 12.0, 'CNN-PPO + TPG (0.5 s / 0.1 s)', fontsize=4.2, ha='center', va='center', color=C_TEAL)

    axp.add_patch(FancyBboxPatch((76.5, 20.5), 28.0, 10.5, boxstyle='round,pad=0,rounding_size=1.2',
                                 fc=F_CORAL, ec=C_CORAL, lw=0.75, zorder=3))
    axp.text(90.5, 24.3, 'Current amplifiers', fontsize=4.9, fontweight='bold', ha='center', va='center', color=C_INK)
    axp.text(90.5, 28.2, r'3-axis $\mathbf{B}(t), \nabla\mathbf{B}(t)$ drive', fontsize=4.2, ha='center', va='center', color=C_CORAL)

    # Wiring arrows: Camera -> PC -> Amplifiers -> Coils
    axp.annotate('', xy=(76.0, 5.2), xytext=(59.0, 5.2),
                 arrowprops=dict(arrowstyle='-|>,head_width=0.25,head_length=0.35', color=C_INK2, lw=0.8), zorder=6)
    axp.text(67.5, 3.4, 'Frames', fontsize=4.2, ha='center', color=C_INK2)
    axp.annotate('', xy=(90.5, 20.0), xytext=(90.5, 15.5),
                 arrowprops=dict(arrowstyle='-|>,head_width=0.25,head_length=0.35', color=C_TEAL, lw=0.8), zorder=6)
    axp.annotate('', xy=(66.5, 25.8), xytext=(76.0, 25.8),
                 arrowprops=dict(arrowstyle='-|>,head_width=0.25,head_length=0.35', color=C_CORAL, lw=0.8), zorder=6)
    axp.text(71.2, 29.0, 'Coil I(t)', fontsize=4.2, ha='center', color=C_CORAL)

    # Right of Panel a: Zoomed Transparent PDMS Channel & Imaging FOV schematic
    rbox(bg, 113.0, 8.8, 65.0, 45.5, fc='white', ec=C_GRID, lw=0.55, r=1.4, z=1)
    bg.text(115.2, 10.4, 'Transparent PDMS channel & imaging FOV', fontsize=5.4,
            fontweight='bold', color=C_INK, va='top', zorder=5)

    axc = add_ax(fig, H, 114.5, 14.5, 62.0, 38.5, spines=False, grid=None)
    axc.set_xlim(0, 62.0)
    axc.set_ylim(38.5, 0)
    axc.axis('off')
    # Bifurcating transparent vessel walls (thick soft lumen + crisp boundary)
    axc.plot([4, 29, 57], [19.0, 19.0, 8.0], color=C_VESSEL_EDGE, lw=12.0, solid_capstyle='round', zorder=1)
    axc.plot([29, 57], [19.0, 29.5], color=C_VESSEL_EDGE, lw=9.8, solid_capstyle='round', zorder=1)
    axc.plot([4, 29, 57], [19.0, 19.0, 8.0], color='#EFF6FF', lw=10.2, solid_capstyle='round', zorder=2)
    axc.plot([29, 57], [19.0, 29.5], color='#EFF6FF', lw=8.0, solid_capstyle='round', zorder=2)
    # Parabolic laminar Poiseuille velocity arrows
    for dy, ln in ((-2.4, 5.5), (0.0, 9.0), (2.4, 5.5)):
        axc.annotate('', xy=(7.5 + ln, 19.0 + dy), xytext=(7.5, 19.0 + dy),
                     arrowprops=dict(arrowstyle='-|>,head_width=0.18,head_length=0.25', color=C_SKY, lw=0.75), zorder=3)
    axc.text(12.0, 27.6, 'Poiseuille flow', fontsize=4.5, color=C_BLUE, ha='center', fontweight='bold')
    # Magnetic cluster + micro-debris + target lesions
    axc.add_patch(Circle((22.5, 19.0), 3.6, fc='none', ec=C_BLUE, lw=0.55, ls='--', zorder=4))
    axc.plot(22.5, 19.0, 'o', ms=4.8, mfc=C_BLUE, mec='white', mew=0.6, zorder=6)
    axc.plot(37.0, 15.8, 'o', ms=3.2, mfc='#475569', mec='white', mew=0.4, zorder=6)
    axc.plot(53.5, 9.3, 'o', ms=4.0, mfc=C_TARGET, mec='white', mew=0.5, zorder=6)
    axc.plot(53.5, 28.2, 'o', ms=4.0, mfc=C_TARGET, mec='white', mew=0.5, zorder=6)
    # Annotations
    axc.text(22.5, 11.4, r'Cluster ($r_r$=80 $\mu$m)', fontsize=4.3, ha='center', color=C_BLUE, fontweight='bold')
    axc.text(39.0, 21.8, r'Debris ($r_p$=50 $\mu$m)', fontsize=4.2, ha='center', color=C_INK2)
    axc.text(10.0, 8.8, 'Lumen 1.0–2.5 mm', fontsize=4.3, ha='left', color=C_INK2)
    # Scale bar
    axc.plot([4.0, 18.0], [34.5, 34.5], color=C_INK, lw=1.1, zorder=6)
    axc.text(11.0, 33.2, '2 mm', fontsize=4.5, ha='center', va='bottom', color=C_INK)
    axc.text(58.0, 35.2, 'Imaging FOV (dashed)', fontsize=4.2, ha='right', color=C_INK3)

    hrule(bg, 2.0, 178.0, 56.8)

    # =========================================================================
    # Panel b: Continuous navigation & bifurcation avoidance in real flow (3 clean slots)
    # =========================================================================
    panel_header(bg, 'b', 'Continuous navigation and bifurcation avoidance in real flow (microscopy acquisition slots)', 2.0, 59.0)
    bw, bgap = 57.2, 2.2
    b_specs = [
        (r'$t_0$ · Release & start', 'In vitro micrograph (to be acquired)', '1 mm'),
        (r'$t_1$ · Bifurcation avoidance', 'In vitro micrograph (to be acquired)', '1 mm'),
        (r'$t_2$ · Target arrival', 'In vitro micrograph (to be acquired)', '1 mm'),
    ]
    for i, (tl, sl, sc) in enumerate(b_specs):
        _draw_micrograph_slot(fig, bg, H, 2.0 + i * (bw + bgap), 65.5, bw, 31.0, tl, sl, sc, n_dots=1)

    hrule(bg, 2.0, 178.0, 99.2)

    # =========================================================================
    # Left column bottom: Panel c (N=1/2/3) & Panel e (Flow regimes — relabeled from PPT 2nd 'c')
    # =========================================================================
    panel_header(bg, 'c', 'Multi-cluster in vitro coordination (N = 1, 2, 3)', 2.0, 101.4)
    cw6, cgap6 = 34.4, 2.2
    for i, n_k in enumerate((1, 2, 3)):
        _draw_micrograph_slot(fig, bg, H, 2.0 + i * (cw6 + cgap6), 107.8, cw6, 31.2,
                              f'N = {n_k}', 'In vitro micrograph (pending)', '2 mm', n_dots=n_k)

    panel_header(bg, 'e', 'Single-cluster navigation under varying flow regimes', 2.0, 141.6)
    e_specs = [
        ('Weak steady', '0.025 mm/s · pending', C_SKY, 'weak'),
        ('Strong steady', '0.10 mm/s · pending', C_BLUE, 'strong'),
        ('Pulsatile flow', '0.05 mm/s · pending', C_AMBER, 'pulsatile'),
    ]
    for i, (tl, sl, col, wf) in enumerate(e_specs):
        _draw_micrograph_slot(fig, bg, H, 2.0 + i * (cw6 + cgap6), 148.0, cw6, 31.2,
                              tl, sl, '1 mm', accent=col, n_dots=1, waveform=wf)

    # =========================================================================
    # Right column bottom: Panel d (Sim-to-real quantitative benchmark: real sim vs pending in vitro)
    # =========================================================================
    panel_header(bg, 'd', 'Sim-to-real quantitative comparison', 113.0, 101.4)

    # Compute exact pre-registered simulation predictions from frozen V3 test runs (120 tasks, 40/regime)
    runs = load_v3_runs()
    tasks = load_v3_tasks('test')
    sim_bars = []
    for fm, lab in (('weak', 'Weak'), ('strong', 'Strong'), ('pulsatile', 'Pulsatile')):
        vals = [r['executed']['safe_success'] for h, r in runs['proposed'].items()
                if tasks[h]['task']['flow_mode'] == fm]
        m, lo, hi = boot_ci(vals, B=4000, seed=len(sim_bars))
        sim_bars.append((lab, len(vals), m * 100.0, lo * 100.0, hi * 100.0))
    all_vals = [r['executed']['safe_success'] for r in runs['proposed'].values()]
    m_all, lo_all, hi_all = boot_ci(all_vals, B=4000, seed=99)
    sim_bars.append(('All', len(all_vals), m_all * 100.0, lo_all * 100.0, hi_all * 100.0))

    axd = add_ax(fig, H, 123.5, 110.5, 53.5, 36.5, spines=True, grid='y')
    w6 = 0.34
    for i, (lab, n_t, m, lo, hi) in enumerate(sim_bars):
        # Solid bar: pre-registered simulation prediction
        axd.bar(i - w6 / 2.0, m, width=w6, color=C_BLUE, zorder=3,
                label='Simulation (pre-registered)' if i == 0 else None)
        axd.plot([i - w6 / 2.0, i - w6 / 2.0], [lo, hi], color=C_INK, lw=0.7, zorder=5)
        axd.text(i - w6 / 2.0, hi + 1.8, f'{m:.0f}%', fontsize=4.3, ha='center', va='bottom', color=C_INK, fontweight='bold')
        # Open dashed bar: in vitro pending (no fabricated values)
        axd.bar(i + w6 / 2.0, 82.0, width=w6, fc=F_LIGHT, ec=C_INK3, lw=0.55, ls='--', zorder=2,
                label='In vitro (pending, n ≥ 10)' if i == 0 else None)
        axd.text(i + w6 / 2.0, 41.0, 'TBD', fontsize=4.1, ha='center', va='center', color=C_INK3, rotation=90)

    axd.set_xticks(range(len(sim_bars)))
    axd.set_xticklabels([x[0] for x in sim_bars], fontsize=4.9)
    axd.set_ylim(0, 118)
    axd.set_yticks([0, 25, 50, 75, 100])
    axd.set_ylabel('Safe success (%)', fontsize=5.6, labelpad=2.0)
    axd.legend(loc='upper right', fontsize=4.2, handlelength=1.1, labelspacing=0.25)

    # Compact Phase I protocol box below Panel d chart
    rbox(bg, 113.5, 155.0, 64.5, 24.2, fc=F_LIGHT, ec=C_RULE, lw=0.55, r=1.1, z=1)
    bg.text(115.5, 156.8, 'Pre-registered Phase I validation protocol', fontsize=4.9,
            fontweight='bold', color=C_INK, va='top', zorder=5)
    proto_lines = [
        'M1: Coil DOF & independent actuation channels',
        'M2: Pairwise interference calibration (0.5–6 mm) → d_safe',
        'M3: Catheter lumen access (≥ 0.6 mm) & release timing',
        'M4: ≥ 10 repeats/regime at ≥ 10 fps; raw video SHA-256',
    ]
    for k, pl in enumerate(proto_lines):
        bg.text(115.5, 162.2 + k * 4.0, pl, fontsize=4.15, color=C_INK2, va='top', zorder=5)

    write_csv(out, 'fig6d_sim_preregistered', ['regime', 'sim_n', 'sim_safe_pct', 'sim_ci_lo', 'sim_ci_hi', 'in_vitro_status'],
              [[lab, n_t, f'{m:.2f}', f'{lo:.2f}', f'{hi:.2f}', 'pending'] for lab, n_t, m, lo, hi in sim_bars])

    caption = """
Fig. 6 | In vitro magnetic actuation platform schematic, microscopy layout and pre-registered sim-to-real benchmark.
a, Left: technical vector schematic of the closed-loop in vitro magnetic actuation rig comprising a programmable
pulsatile perfusion pump (0.025-0.10 mm/s), flow sensor, 3-axis Helmholtz / gradient coil array housing the
transparent PDMS bifurcation phantom, overhead optical microscope (>= 10 fps), real-time CNN-PPO + TPG control
workstation (0.5 s / 0.1 s loop) and three-channel current amplifiers. Right: close-up schematic of the transparent
PDMS channel (lumen 1.0-2.5 mm) illustrating Poiseuille laminar flow, cluster scale (r_r = 80 um), flowing debris
(r_p = 50 um) and optical imaging field of view.
b, Microscopy acquisition slots for single-run continuous navigation and bifurcation avoidance in real flow
(t0 start, t1 bifurcation avoidance, t2 target arrival; scale bars 1 mm).
c, Microscopy acquisition slots for multi-cluster in vitro coordination across N = 1, 2 and 3 clusters (scale
bars 2 mm).
d, Pre-registered sim-to-real quantitative benchmark pairing frozen simulation safe-success predictions across
weak (55.0%), strong (65.0%), pulsatile (67.5%) and overall (62.5%, n = 120; 95% bootstrap CIs) regimes with open
dashed slots reserved for physical in vitro repeats (n >= 10 trials per regime; no in vitro data fabricated),
together with the four-step Phase I measurement protocol (M1-M4).
e, Microscopy acquisition slots for single-cluster navigation under weak steady, strong steady and pulsatile flow
regimes (relabeled from the duplicate panel 'c' in the layout slide; scale bars 1 mm).
"""
    save_figure(fig, out, 'fig6', caption)
