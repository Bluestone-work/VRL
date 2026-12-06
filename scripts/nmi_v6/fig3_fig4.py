"""Generate Nature Machine Intelligence Fig. 3 and Fig. 4."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from scripts.nmi_v6.style import (
    AXIAL_DIR,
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
    ROOT,
    add_ax,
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


ANAT_SHORT = {
    'mca_m1_lvo': 'MCA M1',
    'pulmonary_saddle': 'Pulmonary',
    'coronary_lm_bifurcation': 'Coronary LM',
    'iliac_may_thurner': 'Iliac vein',
    'popliteal_calf_dvt': 'Popliteal',
    'ica_siphon': 'ICA siphon',
    'ica_terminus_t': 'ICA T-fork',
    'carotid_bifurcation': 'Carotid',
    'renal_artery': 'Renal',
    'coronary_rca': 'Coronary RCA',
    'basilar_vertebral': 'Basilar',
    'cerebral_venous_sinus': 'Venous sinus',
    'sma_embolism': 'SMA',
    'femoropopliteal_pad': 'Fem-pop',
    'hcc_portal_multifocal': 'HCC portal',
}


def _pair_min(trace):
    pos = np.asarray([f['pos'] for f in trace])
    act = np.asarray([f['active'] for f in trace], dtype=bool)
    n = pos.shape[1]
    dmin = np.full(len(trace), np.nan)
    pair = np.zeros((len(trace), 2), dtype=int)
    for k in range(len(trace)):
        best = np.inf
        for i in range(n):
            for j in range(i + 1, n):
                if act[k, i] and act[k, j]:
                    d = float(np.linalg.norm(pos[k, i] - pos[k, j]))
                    if d < best:
                        best, pair[k] = d, (i, j)
        if np.isfinite(best):
            dmin[k] = best
    return dmin, pair


def _draw_replay(ax, g, sb, trace, cfg, a0, a1, lw=1.25):
    draw_vessel_tree(ax, g, a0, a1, lw_scale=1.25, z=1)
    pos = np.asarray([f['pos'] for f in trace])
    act = np.asarray([f['active'] for f in trace], dtype=bool)
    for c in range(pos.shape[1]):
        m = act[:, c]
        if m.any():
            ax.plot(pos[m, c, a0], pos[m, c, a1], color=CLUSTER_COLORS[c % 4], lw=lw, zorder=5, solid_capstyle='round')
    for c, st_id in enumerate(cfg['release_stations']):
        q = g.points[st_id]
        ax.plot(q[a0], q[a1], '^', ms=3.2, mfc=CLUSTER_COLORS[c % 4], mec='white', mew=0.4, zorder=7)
    T = g.points[sb.targets]
    ax.plot(T[:, a0], T[:, a1], 'o', ms=2.8, mfc=C_TARGET, mec='white', mew=0.4, zorder=6)
    if act.any():
        box = np.vstack([pos[act][:, [a0, a1]], T[:, [a0, a1]]])
        lo, hi = box.min(0), box.max(0)
        pad = 0.12 * (hi - lo).max() + 1.0
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')


def build_fig3(out: Path):
    """Fig. 3 | Multi-vascular anatomical diversity, cross-anatomy performance and outcome regimes."""
    runs = load_v3_runs()
    tasks = load_v3_tasks('test')
    sp = json.loads((ROOT / 'configs/evaluation_splits.json').read_text())['navigation_dataset_v1']
    TR, HO = list(sp['train_anatomies']), list(sp['holdout_test_anatomies'])

    fig, bg, H = new_page(174.0)

    # =========================================================================
    # Panel a: Anatomical diversity (5 trees) + Scenario factors card
    # =========================================================================
    panel_header(bg, 'a', 'Anatomical diversity and simulation scenario construction', 2.0, 2.0)

    SHOW = [
        ('mca_m1_lvo', 'Cerebral MCA'),
        ('coronary_lm_bifurcation', 'Coronary LM'),
        ('ica_siphon', 'ICA siphon'),
        ('renal_artery', 'Renal artery'),
        ('femoropopliteal_pad', 'Femoropopliteal'),
    ]
    card_w = 25.4
    gap = 1.6
    for i, (an, label) in enumerate(SHOW):
        cx = 2.0 + i * (card_w + gap)
        rbox(bg, cx, 8.8, card_w, 37.0, fc='white', ec=C_GRID, lw=0.55, r=1.2, z=1)
        h = sorted(k for k in runs['proposed'] if tasks[k]['task']['anatomy'] == an)[0]
        sb, g = scene_and_graph(tasks[h]['task'])
        a0, a1 = principal_plane(g)
        ax = add_ax(fig, H, cx + 0.8, 9.6, card_w - 1.6, 29.8, spines=False, grid=None)
        draw_vessel_tree(ax, g, a0, a1, lw_scale=1.15, z=1)
        T = g.points[sb.targets]
        ax.plot(T[:, a0], T[:, a1], 'o', ms=2.8, mfc=C_TARGET, mec='white', mew=0.35, zorder=6)
        if len(sb.particles):
            P = np.asarray(sb.particles)
            ax.plot(P[:, a0], P[:, a1], 'o', ms=1.4, mfc='#475569', mec='none', zorder=5)
        rt = g.points[sb.root_station]
        ax.plot(rt[a0], rt[a1], 's', ms=2.6, mfc=C_INK, mec='white', mew=0.35, zorder=7)
        ax.axis('off')
        sb.probe.close()
        bg.text(cx + card_w / 2.0, 42.6, label, fontsize=5.1, fontweight='bold',
                color=C_INK, ha='center', va='center', zorder=5)

    # Right card: Simulation scenario factors
    fx = 137.4
    rbox(bg, fx, 8.8, 40.6, 37.0, fc=F_LIGHT, ec=C_RULE, lw=0.55, r=1.2, z=1)
    bg.text(fx + 2.0, 10.6, 'Scenario factors', fontsize=5.6, fontweight='bold', color=C_INK, va='top', zorder=5)
    hrule(bg, fx + 1.8, fx + 38.8, 15.2, color=C_GRID, lw=0.45)
    factor_lines = [
        ('Multi-cluster testbed (n = 120):', True),
        ('15 anatomies (9 train + 5 unseen', False),
        ('+ HCC portal) · 3 flow regimes', False),
        ('m = 2–5 targets · N = 1–4 clusters', False),
        ('Dynamic avoidance (n = 768+160):', True),
        ('28 / 48 axial-core micro-debris', False),
        ('4 flow profiles (weak/strong/', False),
        ('pulsatile/jump) · 1st-contact end', False),
    ]
    for k, (line, bold) in enumerate(factor_lines):
        bg.text(fx + 2.0, 16.6 + k * 3.45, line, fontsize=4.35 if not bold else 4.5,
                fontweight='bold' if bold else 'normal', color=C_INK if bold else C_INK2, va='top', zorder=5)

    bg.text(2.0, 47.2, 'Full 9 + 5 anatomical atlas, HCC multifocal portal tree and geometry parameters are provided in Extended Data.',
            fontsize=4.6, color=C_INK3, va='top')

    hrule(bg, 2.0, 178.0, 51.8)

    # =========================================================================
    # Panel b: Anatomy-level heatmap (T1-T9 + Mean T | U1-U5 + Mean U)
    # =========================================================================
    panel_header(bg, 'b', 'Anatomy-level safe navigation: training (T1–T9) vs. held-out unseen anatomies (U1–U5)', 2.0, 54.0)

    by_an = defaultdict(list)
    for h, r in runs['proposed'].items():
        by_an[tasks[h]['task']['anatomy']].append(r['executed'])

    # Group headers
    x_start = 34.5
    cell_w = 8.05
    cell_gap = 0.75
    step_x = cell_w + cell_gap
    # Positions: 0..8 = T1..T9, 9 = Mean T, [extra 2.2 mm gap], 10..14 = U1..U5, 15 = Mean U
    col_specs = []
    for j, an in enumerate(TR):
        col_specs.append((f'T{j+1}', an, x_start + j * step_x, False))
    col_specs.append(('Mean', '__TR_MEAN__', x_start + 9 * step_x, True))
    u_offset = x_start + 10 * step_x + 2.4
    for j, an in enumerate(HO):
        col_specs.append((f'U{j+1}', an, u_offset + j * step_x, False))
    col_specs.append(('Mean', '__HO_MEAN__', u_offset + 5 * step_x, True))

    # Group banner bars
    t_end = x_start + 10 * step_x - cell_gap
    u_end = u_offset + 6 * step_x - cell_gap
    rbox(bg, x_start, 61.2, t_end - x_start, 5.2, fc=F_BLUE, ec='none', r=0.8, z=2)
    bg.text((x_start + t_end) / 2.0, 63.8, 'Training anatomies  (T1–T9, n = 72)',
            fontsize=5.3, fontweight='bold', color=C_BLUE, ha='center', va='center', zorder=4)
    rbox(bg, u_offset, 61.2, u_end - u_offset, 5.2, fc=F_CORAL, ec='none', r=0.8, z=2)
    bg.text((u_offset + u_end) / 2.0, 63.8, 'Held-out unseen  (U1–U5, n = 40)',
            fontsize=5.3, fontweight='bold', color=C_CORAL, ha='center', va='center', zorder=4)
    bg.text(2.5, 68.8, 'Metric', fontsize=5.2, fontweight='bold', color=C_INK, va='center')

    ROW_SPECS = [
        ('Safe success (%)', 'safe_success', 100.0, mpl.colormaps['BuGn'], (0.0, 100.0), '{:.0f}'),
        ('Task completion (%)', 'target_coverage', 100.0, mpl.colormaps['Blues'], (60.0, 100.0), '{:.0f}'),
        ('Wall / debris contact (s)', 'contact', 1.0, mpl.colormaps['OrRd'], (0.0, 40.0), '{:.1f}'),
    ]

    csv_b = []
    for lab, an, cx, is_mean in col_specs:
        bg.text(cx + cell_w / 2.0, 69.0, lab, fontsize=4.8 if not is_mean else 4.7,
                fontweight='bold', color=C_INK if is_mean else C_INK2, ha='center', va='center', zorder=5)
        if an == '__TR_MEAN__':
            ex = [e for a in TR for e in by_an[a]]
        elif an == '__HO_MEAN__':
            ex = [e for a in HO for e in by_an[a]]
        else:
            ex = by_an[an]
        vals = {
            'safe_success': float(np.mean([e['safe_success'] for e in ex])),
            'target_coverage': float(np.mean([e['target_coverage'] for e in ex])),
            'contact': float(np.mean([e['wall_contact_robot_s'] + e['obstacle_contact_robot_s'] for e in ex])),
        }
        csv_b.append([lab, an, len(ex), f"{vals['safe_success']:.4f}", f"{vals['target_coverage']:.4f}", f"{vals['contact']:.4f}"])
        for ri, (_rl, key, sc, cmap, (lo, hi), fmt) in enumerate(ROW_SPECS):
            ry = 72.5 + ri * 8.4
            v = vals[key] * sc
            frac = 0.14 + 0.74 * min(max((v - lo) / (hi - lo), 0.0), 1.0)
            ec_cell = C_INK if is_mean else 'white'
            lw_cell = 0.65 if is_mean else 0.4
            rbox(bg, cx, ry, cell_w, 7.2, fc=cmap(frac), ec=ec_cell, lw=lw_cell, r=0.6, z=3)
            bg.text(cx + cell_w / 2.0, ry + 3.6, fmt.format(v),
                    fontsize=4.8 if not is_mean else 4.7,
                    fontweight='bold' if is_mean else 'normal',
                    color='white' if frac > 0.60 else C_INK,
                    ha='center', va='center', zorder=5)

    for ri, (rl, *_rest) in enumerate(ROW_SPECS):
        bg.text(2.5, 72.5 + ri * 8.4 + 3.6, rl, fontsize=5.1, color=C_INK, va='center')

    # Clean vertical dashed divider between T and U blocks
    div_x = (t_end + u_offset) / 2.0
    bg.plot([div_x, div_x], [61.2, 96.8], color=C_INK3, lw=0.6, ls='--', zorder=4)

    # Compact anatomy code key below heatmap
    t_key = '  ·  '.join(f'T{i+1}: {ANAT_SHORT[a]}' for i, a in enumerate(TR))
    u_key = '  ·  '.join(f'U{i+1}: {ANAT_SHORT[a]}' for i, a in enumerate(HO))
    bg.text(2.5, 99.6, t_key, fontsize=4.15, color=C_INK2, va='top')
    bg.text(2.5, 103.3, u_key + '    (n = 8 tasks per anatomy; contact in robot·s)', fontsize=4.15, color=C_INK2, va='top')

    write_csv(out, 'fig3b_anatomy', ['col', 'anatomy', 'n', 'safe_success', 'target_coverage', 'contact_robot_s'], csv_b)

    hrule(bg, 2.0, 178.0, 108.2)

    # =========================================================================
    # Panel c: Representative Navigation Regimes (CLEARLY DIFFERENTIATED)
    # Fixes PPT red note: "从c中看不出成功/受阻/失败的区别"
    # =========================================================================
    panel_header(bg, 'c', 'Representative navigation regimes: spatial trajectories and synchronized wall-clearance profiles', 2.0, 110.4)

    CASES = [
        dict(
            title='Safe success',
            badge='SAFE · 3/3 targets · 0.0 s contact',
            hash_id='8fc117b32a4dc6f26983b22573fb82bb2f1c5ba585d62fc7ac032d131c51f56c',
            cache='fig3c_8fc117b32a4dc6f2.json.gz',
            accent=C_TEAL,
            tint=F_TEAL,
            callout='Zero contact\nall targets reached',
        ),
        dict(
            title='Contact detour',
            badge='DETOUR · 5/5 targets · 10.5 s contact',
            hash_id='f87e258df04c148323c8333e7647aae675baf6f87480e5ce02ea131ac71f5f57',
            cache='fig3c_f87e258df04c1483.json.gz',
            accent=C_AMBER,
            tint=F_AMBER,
            callout='Wall contact burst\n(recovered -> 5/5)',
        ),
        dict(
            title='Failure / timeout',
            badge='TIMEOUT · 3/4 targets · 36.0 s contact',
            hash_id='1a53a2465e6002370caa5d07d19b726867da8ae3c505193dd84ef77a840c0293',
            cache='fig3c_1a53a2465e600237.json.gz',
            accent=C_CRIMSON,
            tint=F_CORAL,
            callout='Stalled bend;\n1 unreached target',
        ),
    ]

    c_w = 57.2
    c_gap = 2.2
    meta_c = []
    for k, spec in enumerate(CASES):
        cx = 2.0 + k * (c_w + c_gap)
        h = spec['hash_id']
        cached = load_cached_trace(spec['cache'])
        trace = cached['trace']
        e = runs['proposed'][h]['executed']
        t_doc = tasks[h]['task']
        sb, g = scene_and_graph(t_doc)
        a0, a1 = principal_plane(g)

        # Card frame with color-coded top header bar
        rbox(bg, cx, 117.2, c_w, 53.0, fc='white', ec=spec['accent'], lw=0.85, r=1.4, z=1)
        rbox(bg, cx, 117.2, c_w, 6.2, fc=spec['accent'], ec='none', r=1.2, z=2)
        bg.text(cx + 2.2, 120.3, spec['title'], fontsize=5.6, fontweight='bold',
                color='white' if spec['accent'] != C_AMBER else '#111827', va='center', zorder=5)
        bg.text(cx + c_w - 2.0, 120.3, ANAT_SHORT[t_doc['anatomy']] + f" (N={runs['proposed'][h]['configuration']['n']})",
                fontsize=4.6, color='white' if spec['accent'] != C_AMBER else '#111827', ha='right', va='center', zorder=5)

        # Upper trajectory axes
        ax_m = add_ax(fig, H, cx + 1.2, 124.2, c_w - 2.4, 27.5, spines=False, grid=None)
        draw_vessel_tree(ax_m, g, a0, a1, lw_scale=1.2, z=1)
        pos = np.asarray([f['pos'] for f in trace])
        act = np.asarray([f['active'] for f in trace], dtype=bool)
        wall = np.asarray([f['wall'] for f in trace], dtype=float)
        arr = e.get('per_target_arrived') or []
        T = g.points[sb.targets]

        hit_pts = []
        for c in range(pos.shape[1]):
            m = act[:, c]
            if m.any():
                ax_m.plot(pos[m, c, a0], pos[m, c, a1], color=CLUSTER_COLORS[c % 4], lw=1.4, zorder=4, solid_capstyle='round')
                hit = m & (wall[:, c] > 0)
                if hit.any():
                    hit_pts.append(pos[hit, c][:, [a0, a1]])
                    ax_m.plot(pos[hit, c, a0], pos[hit, c, a1], 'x', ms=2.6, mew=0.65, color=C_CRIMSON, zorder=7)
                last = np.flatnonzero(m)[-1]
                ax_m.plot(pos[last, c, a0], pos[last, c, a1], 'o', ms=2.4, mfc=CLUSTER_COLORS[c % 4],
                          mec='white', mew=0.4, zorder=8)

        unreached_pts = []
        for j, pt in enumerate(T):
            got = bool(arr[j]) if j < len(arr) else True
            if got:
                ax_m.plot(pt[a0], pt[a1], 'o', ms=3.4, mfc=C_TEAL, mec='white', mew=0.5, zorder=9)
            else:
                unreached_pts.append((pt[a0], pt[a1]))
                ax_m.plot(pt[a0], pt[a1], 'o', ms=4.8, mfc='white', mec=C_CRIMSON, mew=1.1, zorder=10)
                ax_m.plot(pt[a0], pt[a1], 'x', ms=2.8, mew=0.8, color=C_CRIMSON, zorder=11)

        live = pos[act]
        box = np.vstack([live[:, [a0, a1]], T[:, [a0, a1]]])
        lo, hi = box.min(0), box.max(0)
        span = max((hi - lo).max(), 4.0)
        pad = 0.14 * span + 1.0
        ax_m.set_xlim(lo[0] - pad, hi[0] + pad)
        ax_m.set_ylim(lo[1] - pad, hi[1] + pad)

        # Case-specific crisp visual highlight so regimes are unmistakable
        if k == 1 and hit_pts:
            hp = np.vstack(hit_pts)
            hc = np.median(hp, axis=0)
            rad_ring = max(0.16 * span, 2.2)
            ax_m.add_patch(Circle((hc[0], hc[1]), rad_ring, fc='none', ec=C_AMBER, lw=0.95, ls='--', zorder=12))
            ax_m.text(lo[0] - 0.5 * pad, hi[1] + 0.55 * pad, 'Contact zone (×)', fontsize=4.4,
                      fontweight='bold', color='#B45309', ha='left', va='top', zorder=13)
        elif k == 2 and unreached_pts:
            ux, uy = unreached_pts[0]
            ax_m.add_patch(Circle((ux, uy), max(0.15 * span, 2.0), fc='none', ec=C_CRIMSON, lw=0.95, ls='--', zorder=12))
            ax_m.text(lo[0] - 0.5 * pad, hi[1] + 0.55 * pad, r'Unreached target ($\otimes$)', fontsize=4.4,
                      fontweight='bold', color=C_CRIMSON, ha='left', va='top', zorder=13)
        elif k == 0:
            ax_m.text(lo[0] - 0.5 * pad, hi[1] + 0.55 * pad, 'All 3/3 targets reached · 0 contact',
                      fontsize=4.4, fontweight='bold', color=C_TEAL, ha='left', va='top', zorder=13)
        ax_m.set_aspect('equal', adjustable='box')
        ax_m.axis('off')
        sb.probe.close()

        # Lower synchronized wall-clearance sparkline (makes 0-contact vs detour vs timeout-stall crystal clear!)
        tt = np.array([f['t'] for f in trace])
        clr = np.asarray([f['clearance'] for f in trace], dtype=float)
        # Min clearance across active clusters at each timestep
        clr_active = np.where(act, clr, np.inf)
        min_clr = np.min(clr_active, axis=1)
        valid_c = np.isfinite(min_clr)

        ax_sp = add_ax(fig, H, cx + 8.8, 154.0, c_w - 10.6, 11.2, spines=True, grid=None)
        if valid_c.any():
            tv, cv = tt[valid_c], np.clip(min_clr[valid_c], 0.0, 2.2)
            ax_sp.plot(tv, cv, color=spec['accent'], lw=0.85, zorder=4)
            # Highlight wall-contact intervals (clearance <= 0.01 mm) in crimson
            contact_mask = cv <= 0.015
            ax_sp.fill_between(tv, 0.0, 1.8, where=contact_mask, color=C_CRIMSON, alpha=0.22, lw=0, zorder=2)
            ax_sp.axhline(0.0, color=C_CRIMSON, lw=0.45, ls=':', zorder=3)
        ax_sp.set_xlim(0.0, max(float(tt[-1]), 90.0))
        ax_sp.set_ylim(-0.08, 1.65)
        ax_sp.set_yticks([0.0, 1.5])
        ax_sp.set_yticklabels(['0', '1.5'], fontsize=4.3)
        ax_sp.tick_params(axis='x', labelsize=4.3, pad=1.0, length=1.6)
        ax_sp.tick_params(axis='y', labelsize=4.3, pad=1.0, length=1.6)
        if k == 0:
            ax_sp.set_ylabel('Clear.\n(mm)', fontsize=4.5, labelpad=1.0)
        bg.text(cx + c_w - 1.8, 168.4, spec['badge'] + f" · T={e['T_last_deadline_scored_s']:.0f} s",
                fontsize=4.25, fontweight='bold', color=spec['accent'] if spec['accent'] != C_AMBER else '#B45309',
                ha='right', va='center', zorder=5)

        nt = len(sb.targets)
        got = int(round(e['target_coverage'] * nt))
        meta_c.append([spec['title'], h, t_doc['anatomy'], runs['proposed'][h]['configuration']['n'],
                       e['success'], e['safe_success'], got, nt, e['T_last_deadline_scored_s'],
                       e['wall_contact_robot_s'], e['obstacle_contact_robot_s'], e['failure_reason']])

    write_csv(out, 'fig3c_cases', ['regime', 'base_task_hash', 'anatomy', 'n', 'success', 'safe_success',
                                   'targets_got', 'targets', 'T_last_s', 'wall_contact', 'obstacle_contact',
                                   'failure_reason'], meta_c)

    caption = """
Fig. 3 | Multi-vascular anatomical diversity, cross-anatomy safety and clearly differentiated navigation regimes.
a, Five representative vascular territories from the 15-anatomy benchmark (catheter root as black square, delivery
targets in vermilion, flow-borne obstacle particles in slate) together with the scenario generation factors for both
the 120-task multi-cluster testbed and the 768 + 160 dense dynamic-obstacle benchmark.
b, Per-anatomy performance of the proposed hierarchy across training anatomies (T1-T9, n = 72) and whole-class
held-out unseen anatomies (U1-U5, n = 40; n = 8 tasks per anatomy), reporting safe success (%), target completion (%)
and combined wall + debris contact (robot*s) with group mean columns (T1-T9 safe success 61.1% vs. U1-U5 75.0%;
completion 91.2% vs. 91.4%).
c, Three representative frozen-test episodes highlighting the exact spatial and temporal signatures separating
regimes: Safe success (SMA, N = 3; 3/3 green filled targets reached at 86 s, minimum wall clearance always >= 0.33 mm,
zero contact), Contact detour (HCC portal, N = 4; brief red-shaded wall-contact burst of 10.5 robot*s circled in
amber, followed by recovery to 5/5 targets at 83 s) and Failure / timeout (ICA siphon, N = 2; repeated red-shaded
zero-clearance wall stalls totaling 36.0 robot*s and one hollow crimson unreached target at the 300 s deadline).
"""
    save_figure(fig, out, 'fig3', caption)


def build_fig4(out: Path):
    """Fig. 4 | Hemodynamic disturbances, synchronized avoidance keyframes and axial-core obstacle robustness."""
    from marl.v3.scene import FLOW_MODES
    runs = load_v3_runs()
    tasks = load_v3_tasks('test')

    fig, bg, H = new_page(178.0)

    # =========================================================================
    # Panel a: Paired three-flow-regime replay (same carotid bifurcation)
    # =========================================================================
    panel_header(bg, 'a', 'Paired three-flow-regime evaluation on identical carotid-bifurcation geometry', 2.0, 2.0)

    base_h = sorted(
        h for h, r in runs['proposed'].items()
        if tasks[h]['task']['anatomy'] == 'carotid_bifurcation' and r['configuration']['n'] >= 2
    )[0]
    bt = dict(tasks[base_h]['task'])

    FLOW_SPECS = [
        ('weak', 'Weak steady', '0.025 mm/s', C_SKY, f'fig4a_{base_h[:12]}_weak.json.gz'),
        ('strong', 'Strong steady', '0.10 mm/s', C_BLUE, f'fig4a_{base_h[:12]}_strong.json.gz'),
        ('pulsatile', 'Pulsatile flow', 'nominal 0.05 mm/s', C_AMBER, f'fig4a_{base_h[:12]}_pulsatile.json.gz'),
    ]
    fw = 57.2
    fgap = 2.2
    rows4a = []
    for i, (fm, title, speed_s, fcol, cfile) in enumerate(FLOW_SPECS):
        fx = 2.0 + i * (fw + fgap)
        rbox(bg, fx, 8.8, fw, 33.5, fc='white', ec=C_GRID, lw=0.55, r=1.2, z=1)
        cached = load_cached_trace(cfile)
        summ, trace, cfg = cached['summary'], cached['trace'], cached['cfg']
        task_v = dict(bt, flow_mode=fm)
        sb, g = scene_and_graph(task_v)
        a0, a1 = principal_plane(g)

        ax = add_ax(fig, H, fx + 1.0, 9.8, 31.0, 25.5, spines=False, grid=None)
        _draw_replay(ax, g, sb, trace, cfg, a0, a1, lw=1.3)
        sb.probe.close()

        # Mini waveform icon at top-right of card
        axw = add_ax(fig, H, fx + 34.0, 10.6, 21.0, 6.2, spines=False, grid=None)
        tw = np.linspace(0, 2.0, 80)
        if fm == 'weak':
            yw = np.full_like(tw, 0.25)
        elif fm == 'strong':
            yw = np.full_like(tw, 0.85)
        else:
            yw = 0.45 + 0.35 * np.maximum(np.sin(2.0 * np.pi * tw), 0.0) ** 1.5
        axw.fill_between(tw, 0, yw, color=fcol, alpha=0.22)
        axw.plot(tw, yw, color=fcol, lw=0.9)
        axw.set_xlim(0, 2.0)
        axw.set_ylim(0, 1.1)
        axw.axis('off')

        # Clean right-hand metrics
        verdict = 'Safe success' if summ['safe_success'] else ('Success' if summ['success'] else 'Timeout')
        vcol = C_TEAL if summ['safe_success'] else (C_AMBER if summ['success'] else C_CRIMSON)
        bg.text(fx + 34.0, 18.0, verdict, fontsize=5.0, fontweight='bold', color=vcol, va='top', zorder=5)
        info = (
            f"N = {cfg['n']} clusters\n"
            f"T_last = {summ['T_last_deadline_scored_s']:.0f} s\n"
            f"Contact = {summ['wall_contact_robot_s']:.1f} s\n"
            f"d_min = {summ['min_inter_cluster_distance_mm']:.2f} mm"
        )
        bg.text(fx + 34.0, 22.0, info, fontsize=4.4, color=C_INK2, va='top', linespacing=1.32, zorder=5)

        # Bottom label strip
        rbox(bg, fx + 0.8, 36.6, fw - 1.6, 4.8, fc=F_LIGHT, ec='none', r=0.6, z=2)
        bg.text(fx + 2.4, 39.0, title, fontsize=5.0, fontweight='bold', color=C_INK, va='center', zorder=5)
        bg.text(fx + fw - 2.4, 39.0, speed_s, fontsize=4.7, color=fcol if fcol != C_AMBER else '#B45309',
                fontweight='bold', ha='right', va='center', zorder=5)

        rows4a.append([fm, FLOW_MODES[fm][0], cfg['n'], summ['success'], summ['safe_success'],
                       summ['T_last_deadline_scored_s'], summ['wall_contact_robot_s'],
                       summ['min_inter_cluster_distance_mm']])

    write_csv(out, 'fig4a_flow_replay', ['flow_mode', 'inlet_mm_s', 'n', 'success', 'safe_success',
                                         'T_last_s', 'wall_contact', 'min_pair_mm'], rows4a)

    hrule(bg, 2.0, 178.0, 44.8)

    # =========================================================================
    # Panel b: Synchronized keyframes & clearance/speed telemetry
    # =========================================================================
    panel_header(bg, 'b', 'Synchronized local avoidance keyframes and measured execution telemetry', 2.0, 47.0)

    cand = [
        h for h, r in runs['proposed'].items()
        if r['configuration']['n'] >= 2 and r['executed']['success'] and r['executed']['tpg_hold_robot_s'] > 0
    ]
    pick4b = min(cand, key=lambda h: runs['proposed'][h]['executed']['min_inter_cluster_distance_mm'])
    cached4b = load_cached_trace(f'fig4b_{pick4b[:16]}.json.gz')
    trace = cached4b['trace']
    sb, g = scene_and_graph(tasks[pick4b]['task'])
    a0, a1 = principal_plane(g)

    tt = np.array([f['t'] for f in trace])
    pos = np.asarray([f['pos'] for f in trace])
    act = np.asarray([f['active'] for f in trace], dtype=bool)
    hold = np.asarray([f['hold'] for f in trace], dtype=bool)
    vel = np.linalg.norm(np.asarray([f['vel'] for f in trace]), axis=2)
    n_cl = pos.shape[1]
    dmin, pair = _pair_min(trace)
    k1 = int(np.nanargmin(dmin))
    ci, cj = pair[k1]
    k0 = int(np.searchsorted(tt, tt[k1] - 8.0))
    k2 = min(int(np.searchsorted(tt, tt[k1] + 8.0)), len(tt) - 1)
    ctr = 0.5 * (pos[k1, ci] + pos[k1, cj])

    KF = [
        (k0, r'$t_0$ · Approach', C_BLUE),
        (k1, r'$t_1$ · Avoidance (min $d$)', C_CORAL),
        (k2, r'$t_2$ · Recovery', C_TEAL),
    ]
    for q, (kk, lab, acc) in enumerate(KF):
        kx = 2.0 + q * (fw + fgap)
        rbox(bg, kx, 53.5, fw, 23.0, fc='white', ec=C_GRID, lw=0.55, r=1.1, z=1)
        bg.text(kx + 2.0, 55.2, lab, fontsize=5.1, fontweight='bold', color=acc, va='top', zorder=5)
        bg.text(kx + 2.0, 61.0, f't = {tt[kk]:.1f} s\nd_min = {dmin[kk]:.2f} mm',
                fontsize=4.5, color=C_INK2, va='top', linespacing=1.35, zorder=5)
        if q == 1:
            bg.text(kx + 2.0, 71.2, 'Black edge = TPG hold', fontsize=4.1, color=C_INK, va='top', zorder=5)

        axk = add_ax(fig, H, kx + 19.0, 54.4, 37.0, 21.2, spines=False, grid=None)
        draw_vessel_tree(axk, g, a0, a1, lw_scale=2.8, z=1)
        for c in range(n_cl):
            lo_i = max(0, kk - 28)
            m = act[lo_i:kk + 1, c]
            if m.any():
                axk.plot(pos[lo_i:kk + 1, c, a0][m], pos[lo_i:kk + 1, c, a1][m],
                         color=CLUSTER_COLORS[c % 4], lw=0.95, alpha=0.8, zorder=4)
            if act[kk, c]:
                axk.add_patch(Circle((pos[kk, c, a0], pos[kk, c, a1]), 1.0,
                                     fc='none', ec=CLUSTER_COLORS[c % 4], lw=0.55, ls='--', zorder=5))
                axk.plot(pos[kk, c, a0], pos[kk, c, a1], 'o', ms=3.8, mfc=CLUSTER_COLORS[c % 4],
                         mec='#000000' if hold[kk, c] else 'white', mew=0.85 if hold[kk, c] else 0.5, zorder=7)
        R = 6.0
        axk.set_xlim(ctr[a0] - R * 1.75, ctr[a0] + R * 1.75)
        axk.set_ylim(ctr[a1] - R, ctr[a1] + R)
        axk.set_aspect('equal', adjustable='box')
        axk.axis('off')
    sb.probe.close()

    # Synchronized clearance & speed time-series below keyframes
    ax_cl = add_ax(fig, H, 15.0, 80.5, 162.0, 10.6, spines=True, grid='y')
    ax_cl.plot(tt, dmin, color=C_INK, lw=0.85, zorder=4)
    ax_cl.axhline(2.0, color=C_CRIMSON, lw=0.7, ls='--', zorder=3)
    ax_cl.text(tt[-1] - 2.0, 2.3, r'$d_{\mathrm{safe}} = 2.0$ mm', fontsize=4.6, color=C_CRIMSON, ha='right', va='bottom')
    ytop_cl = max(8.5, float(np.nanpercentile(dmin, 95)))
    ax_cl.set_ylim(0.0, ytop_cl)
    ax_cl.set_yticks([0, 4, 8] if ytop_cl <= 10.0 else [0, 5, 10])
    ax_cl.tick_params(axis='y', labelsize=4.6, pad=1.2)
    ax_cl.set_xticklabels([])
    ax_cl.set_ylabel('Clear.\n(mm)', fontsize=4.9, labelpad=2.0)

    ax_sp = add_ax(fig, H, 15.0, 93.0, 162.0, 10.6, spines=True, grid='y')
    vmax = max(float(np.nanpercentile(vel[act], 99)), 0.15)
    for c in range(n_cl):
        m = act[:, c]
        ax_sp.plot(tt[m], vel[m, c], color=CLUSTER_COLORS[c % 4], lw=0.75, label=f'C{c+1}', zorder=4)
        hm = m & hold[:, c]
        if hm.any():
            ax_sp.fill_between(tt, 0, vmax * 1.15, where=hm, color=CLUSTER_COLORS[c % 4], alpha=0.14, lw=0, zorder=2)
    ax_sp.set_ylim(0.0, vmax * 1.18)
    ax_sp.set_yticks([0.0, round(vmax * 0.5, 1), round(vmax, 1)])
    ax_sp.tick_params(axis='y', labelsize=4.6, pad=1.2)
    ax_sp.set_ylabel('Speed\n(mm/s)', fontsize=4.9, labelpad=2.0)
    ax_sp.set_xlabel('Time (s)', fontsize=5.3, labelpad=1.6)

    for ax_t in (ax_cl, ax_sp):
        ax_t.set_xlim(0.0, float(tt[-1]))
        ax_t.set_xticks([0, 50, 100, 150, 200])
        for q, (kk, _, acc) in enumerate(KF):
            ax_t.axvline(tt[kk], color=acc, lw=0.65, ls='--', zorder=5)
    ax_cl.set_xticklabels([])
    # Timepoint markers above upper plot + inline cluster legend at top-right (zero curve overlap)
    for q, (kk, _, acc) in enumerate(KF):
        tx_mm = 15.0 + 162.0 * float(tt[kk]) / float(tt[-1])
        bg.text(tx_mm, 79.4, [r'$t_0$', r'$t_1$', r'$t_2$'][q], fontsize=4.9, fontweight='bold',
                color=acc, ha='center', va='bottom', zorder=6)
    for c in range(n_cl):
        lx = 136.0 + c * 14.5
        bg.plot([lx, lx + 4.0], [78.6, 78.6], color=CLUSTER_COLORS[c % 4], lw=1.2, zorder=6)
        bg.text(lx + 5.0, 78.6, f'C{c+1}', fontsize=4.6, color=C_INK2, va='center', zorder=6)

    write_csv(out, 'fig4b_trace', ['t_s', 'min_pair_mm'] + [f'speed_c{c}' for c in range(n_cl)]
              + [f'hold_c{c}' for c in range(n_cl)],
              [[f'{tt[k]:.2f}', f'{dmin[k]:.4f}'] + [f'{vel[k, c]:.5f}' for c in range(n_cl)]
               + [int(hold[k, c]) for c in range(n_cl)] for k in range(len(tt))])

    hrule(bg, 2.0, 178.0, 110.2)

    # =========================================================================
    # Panel c: Robustness across obstacle density & flow regimes (768 test routes, Axial-core)
    # Panel d: Failure-mode decomposition (Particle vs Wall vs Timeout)
    # =========================================================================
    panel_header(bg, 'c', 'Robustness across obstacle load & flow regimes (n = 768)', 2.0, 112.4)
    panel_header(bg, 'd', 'Safety cost and failure-mode decomposition (n = 768)', 93.0, 112.4)

    METHODS = [
        ('Pure\npursuit', [AXIAL_DIR / 'baselines/test_pure_pursuit.json'], '#CBD5E1'),
        ('Base\n(QR+PPO)', [AXIAL_DIR / 'baselines/test_base.json'], '#94A3B8'),
        ('Residual\nPPO', [AXIAL_DIR / 'baselines/test_history_safety_04.json'], '#64748B'),
        ('Base +\nrule', [AXIAL_DIR / 'baselines/test_base_old_rule.json'], C_AMBER),
        ('Ours\nCNN-PPO', [AXIAL_DIR / f'forks/seed_{s}/test_routes.json' for s in (62251, 62252, 62253)], C_BLUE),
    ]

    axc = add_ax(fig, H, 13.0, 123.0, 74.0, 41.5, spines=True, grid='y')
    w = 0.155
    csv_cd = []
    # X positions: 0 = 28 debris, 1 = 48 debris
    for mi, (mlab, paths, col) in enumerate(METHODS):
        for ci, cnt in enumerate(('28', '48')):
            all_succ = []
            per_flow = defaultdict(list)
            for p in paths:
                rows = json.loads(p.read_text())[cnt]
                all_succ.append([1.0 if r['ending'] == 'success' else 0.0 for r in rows])
                for fl in ('weak', 'strong', 'pulse', 'jump'):
                    per_flow[fl].append(100.0 * np.mean([r['ending'] == 'success' for r in rows if r['flow'] == fl]))
            # Pool route-level mean across seeds for bootstrap CI
            pooled = np.mean(all_succ, axis=0)
            m, lo, hi = boot_ci(pooled, B=4000, seed=10 * ci + mi)
            xx = ci + (mi - 2.0) * (w + 0.015)
            axc.bar(xx, m * 100.0, width=w, color=col, edgecolor='none', label=mlab.replace('\n', ' ') if ci == 0 else None, zorder=3)
            axc.plot([xx, xx], [lo * 100.0, hi * 100.0], color=C_INK, lw=0.7, zorder=5)
            # Overlay 4 flow-regime range ticks subtly on Ours & Base+rule
            fvals = [float(np.mean(per_flow[fl])) for fl in ('weak', 'strong', 'pulse', 'jump')]
            if mi == 4:
                axc.scatter([xx] * 4, fvals, s=5.0, fc='white', ec=C_INK, lw=0.45, zorder=6)
            axc.text(xx, hi * 100.0 + 1.5, f'{m*100:.1f}', fontsize=4.3, ha='center', va='bottom',
                     fontweight='bold' if mi == 4 else 'normal', color=C_INK)
            csv_cd.append([mlab.replace('\n', ' '), cnt, 'safe_success', f'{m*100:.2f}', f'{lo*100:.2f}', f'{hi*100:.2f}',
                           f'{fvals[0]:.1f}', f'{fvals[1]:.1f}', f'{fvals[2]:.1f}', f'{fvals[3]:.1f}'])

    # Significance brackets on Panel c (Ours vs Base+rule & Residual PPO)
    for ci, p_txt in ((0, 'p = 0.007'), (1, 'p = 0.008')):
        x_rule = ci + (3 - 2.0) * (w + 0.015)
        x_ours = ci + (4 - 2.0) * (w + 0.015)
        yb = 72.5 if ci == 0 else 58.0
        axc.plot([x_rule, x_rule, x_ours, x_ours], [yb - 1.5, yb, yb, yb - 1.5], color=C_INK, lw=0.55)
        axc.text((x_rule + x_ours) / 2.0, yb + 0.8, p_txt, fontsize=4.1, ha='center', va='bottom', color=C_INK)

    axc.set_xticks([0, 1])
    axc.set_xticklabels(['28 axial-core debris\n(4 flow regimes)', '48 axial-core debris\n(4 flow regimes)'], fontsize=5.3)
    axc.set_ylim(0, 82)
    axc.set_yticks([0, 20, 40, 60, 80])
    axc.set_ylabel('Safe arrival success (%)', fontsize=5.8, labelpad=2.0)
    axc.legend(loc='upper right', ncol=2, fontsize=4.4, handlelength=1.1, columnspacing=0.6, labelspacing=0.25)

    # Panel d: Failure-mode stacked bars (Particle collision / Wall collision / Timeout)
    axd = add_ax(fig, H, 103.5, 123.0, 73.5, 41.5, spines=True, grid='y')
    xs_d = []
    xlabs_d = []
    # Interleave 28 and 48 per method for direct comparison, or group 28 on left & 48 on right
    for ci, cnt in enumerate(('28', '48')):
        offset = ci * 6.0
        for mi, (mlab, paths, _) in enumerate(METHODS):
            xx = offset + mi
            p_rates, w_rates, t_rates = [], [], []
            for p in paths:
                rows = json.loads(p.read_text())[cnt]
                n_r = len(rows)
                p_rates.append(100.0 * sum(r['ending'] == 'collision' and (r['particle_s'] > 0 or r['particle_events'] > 0) for r in rows) / n_r)
                w_rates.append(100.0 * sum(r['ending'] == 'collision' and r['wall_s'] > 0 and r['particle_s'] == 0 and r['particle_events'] == 0 for r in rows) / n_r)
                t_rates.append(100.0 * sum(r['ending'] in ('timeout', 'lost') for r in rows) / n_r)
            pm, wm, tm = float(np.mean(p_rates)), float(np.mean(w_rates)), float(np.mean(t_rates))
            axd.bar(xx, pm, width=0.68, color=C_CRIMSON, alpha=0.88,
                    label='Particle collision' if (ci == 0 and mi == 0) else None, zorder=3)
            axd.bar(xx, wm, bottom=pm, width=0.68, color=C_AMBER, alpha=0.88,
                    label='Wall-only collision' if (ci == 0 and mi == 0) else None, zorder=3)
            axd.bar(xx, tm, bottom=pm + wm, width=0.68, color='#94A3B8',
                    label='Timeout / lost' if (ci == 0 and mi == 0) else None, zorder=3)
            tot_fail = pm + wm + tm
            axd.text(xx, tot_fail + 1.5, f'{pm:.0f}%', fontsize=4.2, ha='center', va='bottom',
                     color=C_CRIMSON, fontweight='bold' if mi == 4 else 'normal')
            xs_d.append(xx)
            xlabs_d.append(['PP', 'Base', 'Res', 'Rule', 'Ours'][mi])
            csv_cd.append([mlab.replace('\n', ' '), cnt, 'failure_breakdown', f'{pm:.2f}', f'{wm:.2f}', f'{tm:.2f}', '', '', '', ''])

    axd.axvline(5.0, color=C_RULE, lw=0.6, ls='--')
    axd.text(2.0, 108.0, '28 debris', fontsize=5.1, fontweight='bold', color=C_INK2, ha='center', va='top')
    axd.text(8.0, 108.0, '48 debris', fontsize=5.1, fontweight='bold', color=C_INK2, ha='center', va='top')
    axd.set_xticks(xs_d)
    axd.set_xticklabels(xlabs_d, fontsize=4.7)
    axd.set_ylim(0, 114)
    axd.set_yticks([0, 25, 50, 75, 100])
    axd.set_ylabel('Failure rate decomposition (%)', fontsize=5.8, labelpad=2.0)
    axd.legend(loc='upper right', bbox_to_anchor=(1.0, 0.90), fontsize=4.3, handlelength=1.0, labelspacing=0.25)

    bg.text(103.5, 173.2, 'Red labels above bars denote particle-collision rate (%); PP = Pure pursuit, Res = Residual PPO, Rule = Base+rule.',
            fontsize=4.25, color=C_INK3, va='top')

    write_csv(out, 'fig4cd_axial_robustness',
              ['method', 'obstacles', 'type', 'val1', 'val2', 'val3', 'weak', 'strong', 'pulse', 'jump'], csv_cd)

    caption = """
Fig. 4 | Hemodynamic disturbances, synchronized avoidance telemetry and axial-core dynamic obstacle robustness.
a, Illustrative paired replay of one carotid-bifurcation scene across three hemodynamic regimes (weak steady
0.025 mm/s, strong steady 0.10 mm/s, pulsatile nominal 0.05 mm/s) with identical geometry, lesions and obstacles,
showing flow waveforms, executed trajectories and minimum inter-cluster spacing.
b, Synchronized close-approach keyframes (t0 = 44.2 s approach, t1 = 52.2 s closest avoidance at d_min = 2.33 mm,
t2 = 60.2 s recovery) with 1 mm dashed safety circles (touching equals d_safe = 2.0 mm) and black outlines marking
TPG holds, aligned above measured minimum inter-cluster clearance and per-cluster speed traces.
c, Safe arrival success on the repaired Poiseuille-core micro-thrombus benchmark (768 held-out test routes at 28
and 48 debris across weak, strong, pulsatile and flow-jump regimes; bars = mean, whiskers = 95% bootstrap CIs,
white circles on Ours = 4 individual flow-regime means; exact McNemar p values annotated). Pure-continuous
multimodal CNN-PPO (3 seeds) achieves 62.9% +/- 0.8% (@28) and 48.1% +/- 0.6% (@48) without any external guide,
candidate menu or rule, whereas unguided pure pursuit collapses to 1.0% / 0.5%.
d, Failure-mode decomposition on the same 768 routes showing particle collisions (crimson), wall-only collisions
(amber) and timeouts (slate). Ours reduces particle collisions from 98.7% (pure pursuit) and 37.6% (residual PPO)
to 9.6% at 28 debris, and from 96.7% / 42.1% to 20.7% at 48 debris.
"""
    save_figure(fig, out, 'fig4', caption)
