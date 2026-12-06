"""Generate Nature Machine Intelligence Fig. 1 and Fig. 2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

from scripts.nmi_v6.style import (
    AXIAL_DIR,
    BASE_GREYS,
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
    F_PURPLE,
    F_TEAL,
    HOLLOW_DIR,
    RLR_DIR,
    add_ax,
    arrow,
    draw_quadrotor_icon,
    draw_vessel_tree,
    flow_node,
    hrule,
    load_v3_runs,
    load_v3_tasks,
    new_page,
    panel_header,
    principal_plane,
    rbox,
    save_figure,
    scene_and_graph,
    vrule,
    write_csv,
)


def build_fig1(out: Path):
    """Fig. 1 | Cross-domain transfer, hierarchical framework and closed-loop vascular control."""
    runs = load_v3_runs()
    tasks = load_v3_tasks('test')
    ok = [
        h for h, r in runs['proposed'].items()
        if r['configuration']['n'] == 3 and tasks[h]['task']['anatomy'] == 'coronary_lm_bifurcation'
    ]
    pick = sorted(ok)[0]
    task_doc = tasks[pick]
    sb, g = scene_and_graph(task_doc['task'])
    a0, a1 = principal_plane(g)

    fig, bg, H = new_page(164.0)

    # =========================================================================
    # Panel a: Transfer schematic + 3D vascular task + local biplane sensing
    # =========================================================================
    panel_header(bg, 'a', 'Algorithmic transfer, multifocal vascular task and local biplane sensing', 2.0, 2.0)

    # --- a1 (Left): Aerial swarm -> Vascular microrobot cluster transfer ---
    rbox(bg, 2.0, 8.5, 55.0, 64.5, fc=F_LIGHT, ec=C_RULE, lw=0.5, r=1.4, z=1)
    bg.text(4.0, 10.2, 'Cross-domain algorithmic transfer', fontsize=5.8, fontweight='bold', color=C_INK, va='top', zorder=5)

    ax_tr = add_ax(fig, H, 3.2, 13.8, 52.6, 22.0, spines=False, grid=None)
    ax_tr.set_xlim(0, 52.6)
    ax_tr.set_ylim(22.0, 0)
    ax_tr.axis('off')
    # Aerial swarm sub-box (left)
    ax_tr.add_patch(FancyBboxPatch((0.5, 1.0), 20.5, 16.5, boxstyle='round,pad=0,rounding_size=1.2',
                                   fc='white', ec='#CBD5E1', lw=0.55, zorder=1))
    ax_tr.text(10.75, 2.6, 'Aerial swarm', fontsize=5.0, fontweight='bold', ha='center', va='top', color=C_INK2)
    # Planned trajectories in open space
    ax_tr.plot([3.2, 9.0, 17.8], [13.8, 9.5, 6.4], ls='--', color=C_BLUE, lw=0.65, alpha=0.8, zorder=2)
    ax_tr.plot([3.6, 11.2, 17.4], [15.4, 13.0, 12.2], ls='--', color=C_CORAL, lw=0.65, alpha=0.8, zorder=2)
    ax_tr.plot([7.2, 12.8, 16.2], [7.2, 7.6, 9.4], ls='--', color=C_TEAL, lw=0.65, alpha=0.8, zorder=2)
    draw_quadrotor_icon(ax_tr, 6.2, 11.6, s=1.35, color=C_BLUE)
    draw_quadrotor_icon(ax_tr, 11.5, 13.2, s=1.35, color=C_CORAL)
    draw_quadrotor_icon(ax_tr, 13.6, 7.8, s=1.35, color=C_TEAL)
    ax_tr.text(10.75, 19.6, 'MAPF / TPG + MARL', fontsize=4.6, ha='center', va='center', color=C_INK3)

    # Transfer arrow
    ax_tr.annotate('', xy=(30.8, 9.3), xytext=(22.0, 9.3),
                   arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.45',
                                   color=C_BLUE, lw=1.1, shrinkA=0, shrinkB=0))
    ax_tr.text(26.4, 6.4, 'Transfer', fontsize=4.8, fontweight='bold', ha='center', color=C_BLUE)
    ax_tr.text(26.4, 12.2, 'adapted', fontsize=4.4, ha='center', color=C_INK3)

    # Vascular cluster sub-box (right)
    ax_tr.add_patch(FancyBboxPatch((31.6, 1.0), 20.5, 16.5, boxstyle='round,pad=0,rounding_size=1.2',
                                   fc='white', ec=C_BLUE, lw=0.6, zorder=1))
    ax_tr.text(41.85, 2.6, 'Vascular clusters', fontsize=5.0, fontweight='bold', ha='center', va='top', color=C_BLUE)
    # Bifurcating lumen schematic
    ax_tr.plot([33.2, 41.2, 49.8], [11.6, 11.6, 7.0], color=C_VESSEL_EDGE, lw=5.8, solid_capstyle='round', zorder=2)
    ax_tr.plot([41.2, 49.8], [11.6, 15.0], color=C_VESSEL_EDGE, lw=4.8, solid_capstyle='round', zorder=2)
    ax_tr.plot([33.2, 41.2, 49.8], [11.6, 11.6, 7.0], color=F_BLUE, lw=4.6, solid_capstyle='round', zorder=2.5)
    ax_tr.plot([41.2, 49.8], [11.6, 15.0], color=F_BLUE, lw=3.6, solid_capstyle='round', zorder=2.5)
    # Clusters & flow inside
    ax_tr.plot(36.2, 11.6, 'o', ms=3.4, mfc=C_BLUE, mec='white', mew=0.4, zorder=4)
    ax_tr.plot(45.2, 9.5, 'o', ms=3.4, mfc=C_CORAL, mec='white', mew=0.4, zorder=4)
    ax_tr.plot(45.8, 13.4, 'o', ms=3.4, mfc=C_TEAL, mec='white', mew=0.4, zorder=4)
    ax_tr.plot(49.5, 7.1, 'o', ms=2.4, mfc=C_TARGET, mec='white', mew=0.3, zorder=4)
    ax_tr.plot(49.5, 14.9, 'o', ms=2.4, mfc=C_TARGET, mec='white', mew=0.3, zorder=4)
    ax_tr.text(41.85, 19.6, 'Graph + continuous RL', fontsize=4.6, ha='center', va='center', color=C_BLUE)

    # 3 crisp domain-constraint mapping rows
    rows_map = [
        ('Open 3D airspace', 'Lumen-confined tree', 'Catheter release; wall contact = harm'),
        ('Independent rotors', 'Shared magnetic field', 'Selective actuation needs d_safe ≥ 2 mm'),
        ('Onboard LiDAR', 'Delayed biplane imaging', 'Pulsatile flow & 50 μm moving debris'),
    ]
    for idx, (src, dst, note) in enumerate(rows_map):
        yy = 37.5 + idx * 11.4
        rbox(bg, 3.6, yy, 51.8, 9.8, fc='white', ec=C_GRID, lw=0.5, r=0.9, z=2)
        bg.text(5.2, yy + 1.5, src, fontsize=4.8, color=C_INK2, va='top', zorder=4)
        arrow(bg, 23.0, yy + 3.0, 26.8, yy + 3.0, color=C_BLUE, lw=0.6, head=1.8)
        bg.text(28.0, yy + 1.5, dst, fontsize=4.8, fontweight='bold', color=C_INK, va='top', zorder=4)
        bg.text(5.2, yy + 5.7, note, fontsize=4.4, color=C_INK3, va='top', zorder=4)

    # --- a2 (Center): Real 3D multifocal vascular navigation scene ---
    rbox(bg, 59.5, 8.5, 69.0, 64.5, fc='white', ec=C_RULE, lw=0.5, r=1.4, z=1)
    bg.text(61.5, 10.2, '3D multifocal vascular task (coronary LM bifurcation)', fontsize=5.8,
            fontweight='bold', color=C_INK, va='top', zorder=5)

    ax_v = add_ax(fig, H, 60.8, 14.2, 66.4, 53.0, spines=False, grid=None)
    draw_vessel_tree(ax_v, g, a0, a1, lw_scale=1.9, z=1)
    cfg = runs['proposed'][pick]['configuration']
    for c, route in enumerate(cfg['routes']):
        P = g.points[route]
        ax_v.plot(P[:, a0], P[:, a1], color=CLUSTER_COLORS[c], lw=1.65, zorder=4, solid_capstyle='round')
    for c, st_id in enumerate(cfg['release_stations']):
        q = g.points[st_id]
        ax_v.plot(q[a0], q[a1], '^', ms=5.0, mfc=CLUSTER_COLORS[c], mec='white', mew=0.55, zorder=7)
    T = g.points[sb.targets]
    ax_v.plot(T[:, a0], T[:, a1], 'o', ms=4.3, mfc=C_TARGET, mec='white', mew=0.5, zorder=8)
    if len(sb.particles):
        P_obs = np.asarray(sb.particles)
        ax_v.plot(P_obs[:, a0], P_obs[:, a1], 'o', ms=2.1, mfc='#475569', mec='white', mew=0.25, zorder=6)
    rt = g.points[sb.root_station]
    ax_v.plot(rt[a0], rt[a1], 's', ms=4.4, mfc=C_INK, mec='white', mew=0.5, zorder=9)
    # Add clean 10 mm scale bar inside vessel render
    xl, xr = ax_v.get_xlim()
    yb, yt = ax_v.get_ylim()
    sb_len = 10.0
    sx0 = xr - 0.05 * (xr - xl) - sb_len
    sy0 = yb + 0.06 * (yt - yb)
    ax_v.plot([sx0, sx0 + sb_len], [sy0, sy0], color=C_INK, lw=1.1, zorder=10)
    ax_v.text(sx0 + sb_len / 2.0, sy0 + 0.03 * (yt - yb), '10 mm', fontsize=4.8,
              ha='center', va='bottom', color=C_INK, zorder=10)
    ax_v.axis('off')
    sb.probe.close()
    bg.text(61.5, 68.5, f'N = 3 clusters · {len(sb.targets)} delivery targets · {len(g.points)} graph stations',
            fontsize=4.9, color=C_INK2, va='top', zorder=5)

    # --- a3 (Right): Local biplane sensing + Task & cluster legend ---
    rbox(bg, 131.0, 8.5, 47.0, 39.5, fc='white', ec=C_RULE, lw=0.5, r=1.4, z=1)
    bg.text(133.0, 10.2, 'Local biplane sensing (0.5 s)', fontsize=5.8, fontweight='bold', color=C_INK, va='top', zorder=5)

    ax_s = add_ax(fig, H, 132.5, 14.5, 44.0, 26.5, spines=False, grid=None)
    ax_s.set_xlim(0, 44.0)
    ax_s.set_ylim(26.5, 0)
    ax_s.axis('off')
    # Orthogonal projection label badges
    ax_s.add_patch(FancyBboxPatch((0.8, 0.5), 11.5, 4.4, boxstyle='round,pad=0,rounding_size=0.8',
                                  fc=F_BLUE, ec=C_BLUE, lw=0.45))
    ax_s.text(6.55, 2.7, 'XY / XZ masks', fontsize=4.4, ha='center', va='center', color=C_BLUE, fontweight='bold')
    ax_s.add_patch(FancyBboxPatch((13.6, 0.5), 29.6, 4.4, boxstyle='round,pad=0,rounding_size=0.8',
                                  fc=F_LIGHT, ec=C_GRID, lw=0.45))
    ax_s.text(28.4, 2.7, 'pose · drift · spacing · debris tracks', fontsize=4.3, ha='center', va='center', color=C_INK2)
    # Lumen tube schematic
    ax_s.add_patch(FancyBboxPatch((1.5, 8.2), 41.0, 11.2, boxstyle='round,pad=0,rounding_size=4.6',
                                  fc=F_BLUE, ec=C_VESSEL_EDGE, lw=1.0, zorder=2))
    # Laminar flow arrows
    for yy, x0, x1 in ((10.6, 33.0, 39.2), (13.8, 32.0, 40.5), (17.0, 33.0, 39.2)):
        ax_s.annotate('', xy=(x1, yy), xytext=(x0, yy),
                      arrowprops=dict(arrowstyle='-|>,head_width=0.22,head_length=0.3',
                                      color=C_SKY, lw=0.75, shrinkA=0, shrinkB=0), zorder=3)
    ax_s.text(36.4, 21.8, 'Pulsatile flow', fontsize=4.5, ha='center', color=C_BLUE)
    # Two clusters + safety spacing
    ax_s.add_patch(plt.Circle((10.5, 13.8), 3.3, fc='none', ec=C_BLUE, lw=0.5, ls='--', zorder=3))
    ax_s.plot(10.5, 13.8, 'o', ms=5.0, mfc=C_BLUE, mec='white', mew=0.6, zorder=5)
    ax_s.add_patch(plt.Circle((25.5, 13.8), 3.3, fc='none', ec=C_CORAL, lw=0.5, ls='--', zorder=3))
    ax_s.plot(25.5, 13.8, 'o', ms=5.0, mfc=C_CORAL, mec='white', mew=0.6, zorder=5)
    ax_s.annotate('', xy=(23.6, 13.8), xytext=(12.4, 13.8),
                  arrowprops=dict(arrowstyle='<|-|>,head_width=0.2,head_length=0.28',
                                  color=C_INK, lw=0.65, shrinkA=0, shrinkB=0), zorder=6)
    ax_s.text(18.0, 11.3, r'$d \geq 2$ mm', fontsize=4.7, fontweight='bold', ha='center', color=C_INK, zorder=6)
    # Moving micro-thrombus debris
    ax_s.plot(18.6, 16.5, 'o', ms=2.8, mfc='#475569', mec='white', mew=0.35, zorder=5)
    ax_s.annotate('', xy=(22.4, 16.5), xytext=(19.2, 16.5),
                  arrowprops=dict(arrowstyle='-|>', color='#475569', lw=0.55, shrinkA=0, shrinkB=0), zorder=5)
    ax_s.text(13.8, 21.8, r'Debris ($r_p$=50 $\mu$m)', fontsize=4.5, ha='center', color=C_INK2)
    bg.text(133.0, 43.2, 'Camera-only estimation · zero ground-truth state',
            fontsize=4.6, color=C_INK2, va='top', zorder=5)

    # Legend card
    rbox(bg, 131.0, 50.5, 47.0, 22.5, fc='white', ec=C_RULE, lw=0.5, r=1.4, z=1)
    bg.text(133.0, 52.0, 'Task & cluster legend', fontsize=5.6, fontweight='bold', color=C_INK, va='top', zorder=5)
    leg_items = [
        (134.5, 57.5, '^', CLUSTER_COLORS[0], 'Cluster 1 route'),
        (156.5, 57.5, '^', CLUSTER_COLORS[1], 'Cluster 2 route'),
        (134.5, 62.5, '^', CLUSTER_COLORS[2], 'Cluster 3 route'),
        (156.5, 62.5, 'o', C_TARGET, 'Delivery target'),
        (134.5, 67.5, 's', C_INK, 'Catheter root'),
        (156.5, 67.5, 'o', '#475569', 'Flow debris'),
    ]
    for lx, ly, mk, col, lab in leg_items:
        bg.plot([lx], [ly], marker=mk, ms=3.8 if mk != 'o' or col == C_TARGET else 2.8,
                mfc=col, mec='white', mew=0.4, zorder=5)
        bg.text(lx + 2.5, ly, lab, fontsize=4.7, color=C_INK2, va='center', zorder=5)

    # =========================================================================
    # Bottom Row: Panels b, c, d (3-stage closed-loop control architecture)
    # =========================================================================
    hrule(bg, 2.0, 178.0, 76.5)

    columns = [
        (2.0, 'b', 'Global planning & coordination', F_BLUE, C_BLUE, [
            ('Preoperative geometry & targets', 'CTA vessel tree & multifocal lesion sites'),
            ('Geodesic allocation & routing', 'Joint cluster count N*, release sites & tours'),
            ('Release-aware TPG ordering', 'Precedence order · hold / release timing'),
        ]),
        (62.5, 'c', 'Continuous RL local decision', F_TEAL, C_TEAL, [
            ('Deployable observations', 'Biplane masks, ego-motion & debris tracks'),
            ('Perception & dynamics encoder', 'Multi-scale CNN, PointNet & drift (μ, σ)'),
            ('Shared continuous PPO policy', 'Direct 3D displacement Δp_t (≤ 1.1 mm)'),
        ]),
        (123.0, 'd', 'Safe execution & feedback', F_CORAL, C_CORAL, [
            ('TPG passage authorization', 'Proceed through fork or hold upstream'),
            ('Safety & actuator constraints', 'Wall clearance, d_safe shield & 0.1 s PD'),
            ('Physical actuation & sensing', 'Next biplane frame, pose & local flow'),
        ]),
    ]

    col_w = 55.0
    box_h = 16.5
    ys = [87.5, 109.5, 131.5]
    for px, letter, ptitle, tint, accent, boxes in columns:
        panel_header(bg, letter, ptitle, px, 79.2)
        for k, (bt, bs) in enumerate(boxes):
            flow_node(bg, px + 1.0, ys[k], col_w - 2.0, box_h, bt, bs,
                      fc=tint if k == 2 else F_LIGHT, ec=accent if k == 2 else C_RULE,
                      lw=0.75 if k == 2 else 0.55, accent_bar=accent, tsize=5.5, bsize=4.7)
            if k > 0:
                cx = px + col_w / 2.0
                arrow(bg, cx, ys[k - 1] + box_h + 0.4, cx, ys[k] - 0.5, color=accent, lw=0.75)

    # Inter-column horizontal arrows (b -> c -> d)
    ymid = ys[2] + box_h / 2.0
    arrow(bg, 56.5, ymid, 63.1, ymid, color=C_BLUE, lw=0.85, head=2.3)
    bg.text(59.8, ymid - 2.2, 'Routes\nTPG', fontsize=4.3, color=C_BLUE, ha='center', va='bottom', fontweight='bold')

    arrow(bg, 117.0, ymid, 123.6, ymid, color=C_TEAL, lw=0.85, head=2.3)
    bg.text(120.3, ymid - 2.0, r'$\Delta\mathbf{p}_t$', fontsize=5.2, color=C_TEAL, ha='center', va='bottom', fontweight='bold')

    # Closed-loop feedback line (d bottom -> c & b bottom)
    fb_y = 155.8
    dx_mid = 123.0 + col_w / 2.0
    cx_mid = 62.5 + col_w / 2.0
    bx_mid = 2.0 + col_w / 2.0
    bg.plot([dx_mid, dx_mid], [ys[2] + box_h + 0.4, fb_y], color=C_INK2, lw=0.7, ls='--', zorder=4)
    bg.plot([dx_mid, bx_mid], [fb_y, fb_y], color=C_INK2, lw=0.7, ls='--', zorder=4)
    arrow(bg, cx_mid, fb_y, cx_mid, ys[2] + box_h + 0.6, color=C_INK2, lw=0.7, ls='--', head=2.1)
    arrow(bg, bx_mid, fb_y, bx_mid, ys[2] + box_h + 0.6, color=C_INK2, lw=0.7, ls='--', head=2.1)
    bg.text((cx_mid + dx_mid) / 2.0, fb_y + 1.5,
            'Closed-loop imaging feedback (next 0.5 s decision cycle)',
            fontsize=4.9, color=C_INK2, ha='center', va='top', fontweight='bold')

    write_csv(out, 'fig1a_scene', ['field', 'value'], [
        ['base_task_hash', pick],
        ['anatomy', task_doc['task']['anatomy']],
        ['n_targets', task_doc['task']['n_targets']],
        ['flow_mode', task_doc['task']['flow_mode']],
        ['pattern', task_doc['task']['pattern']],
        ['obstacles', task_doc['task']['obstacles']],
        ['planner_n', runs['proposed'][pick]['configuration']['n']],
        ['stations', len(g.points)],
    ])

    caption = f"""
Fig. 1 | Cross-domain algorithmic transfer, hierarchical control framework and closed-loop vascular navigation.
a, Left: structural transfer from aerial-swarm multi-agent path finding (MAPF), temporal plan graphs (TPG) and
decentralized reinforcement learning to magnetic microrobot clusters, mapping open airspace, independent thrust
and onboard LiDAR onto lumen-confined vessel trees, shared external magnetic fields (requiring minimum spacing
d_safe >= 2 mm) and delayed biplane imaging under pulsatile flow. Centre: representative frozen-test multifocal
coronary left-main bifurcation task (base_task_hash {pick[:12]}; 5 delivery targets, N = 3 planned clusters,
release stations as triangles, catheter root as black square). Right: local biplane sensing (orthogonal XY/XZ
masks) extracting cluster pose, command-aligned flow drift, inter-cluster spacing and moving micro-debris tracks
(r_p = 50 um) every 0.5 s without ground-truth state access.
b-d, Three-stage closed-loop decision hierarchy: preoperative global configuration, geodesic allocation and
release-aware TPG ordering (b); perception-driven multimodal continuous PPO outputting direct 3D displacements
Delta p_t within a 1.10 mm ball (c); and TPG passage authorization, wall/spacing safety projection and 0.1 s PD
servo execution closing the imaging feedback loop (d).
"""
    save_figure(fig, out, 'fig1', caption)


def build_fig2(out: Path):
    """Fig. 2 | Unified perception-prediction-policy network, multi-seed RL learning and ablations."""
    fig, bg, H = new_page(168.0)

    # =========================================================================
    # Panel a: Unified Computation Graph (y = 2.0 .. 84.0)
    # =========================================================================
    panel_header(bg, 'a', 'Unified multi-scale biplane perception, dynamics prediction and pure-continuous PPO graph', 2.0, 2.0)

    # Row 1: Deployable Inputs (y = 9.5 .. 23.5)
    y1, h1 = 9.5, 14.0
    flow_node(bg, 2.5, y1, 55.0, h1, 'Biplane visual observation',
              '81×81 XY/XZ masks (3-frame coarse\n+ high-res fovea) · 26-dir stereo rays',
              fc=F_BLUE, ec=C_BLUE, accent_bar=C_BLUE, tsize=5.4, bsize=4.6)
    flow_node(bg, 62.5, y1, 55.0, h1, 'Ego-motion & route context',
              'Command-aligned flow drift v̂_drift\nvelocity history · local target vector',
              fc=F_BLUE, ec=C_BLUE, accent_bar=C_BLUE, tsize=5.4, bsize=4.6)
    flow_node(bg, 122.5, y1, 55.0, h1, 'Dynamic obstacle tracks',
              'Peak-unmixed & epipolar-recovered\n5-slot debris offsets & velocities',
              fc=F_BLUE, ec=C_BLUE, accent_bar=C_BLUE, tsize=5.4, bsize=4.6)

    # Row 2: Feature fusion, dynamics predictor, continuous multimodal actor (y = 29.5 .. 47.5)
    y2, h2 = 29.5, 18.0
    flow_node(bg, 2.5, y2, 55.0, h2, 'Multi-scale CNN + PointNet',
              'Decoupled 2D CNN + 4-head ego-relational\nPointNet → temporal state s_t',
              fc=F_BLUE, ec=C_BLUE, accent_bar=C_BLUE, tsize=5.4, bsize=4.6)
    flow_node(bg, 62.5, y2, 55.0, h2, 'Action-conditioned dynamics',
              'Frozen NLL ensemble (μ_k, σ_k · 0.07 ms)\n+ camera kinematic clearance f_k\nRMSE 0.139 mm · 2σ cov. 89.0%',
              fc=F_TEAL, ec=C_TEAL, accent_bar=C_TEAL, tsize=5.4, bsize=4.45)
    flow_node(bg, 122.5, y2, 55.0, h2, 'Multimodal continuous Actor',
              '8 continuous 3D proposals {z_1..z_8}\n+ neural mode scorer (argmax / sample)\nNo external guide, menu or rule',
              fc=F_BLUE, ec=C_BLUE, accent_bar=C_BLUE, tsize=5.4, bsize=4.45)

    # Row 3: Critic, Training-only PPO update, Continuous Output -> Execution (y = 54.0 .. 69.5)
    y3, h3 = 54.0, 15.5
    flow_node(bg, 2.5, y3, 55.0, h3, 'Decoupled Value V(s_t)',
              'Independent visual + PointNet critic\nPre-warmed on on-policy rollouts',
              fc=F_GRAY, ec=C_INK3, accent_bar=C_INK3, tsize=5.4, bsize=4.6)
    rbox(bg, 62.5, y3, 55.0, h3, fc=F_GRAY, ec=C_INK3, lw=0.6, ls='--', r=1.2, z=3)
    bg.text(64.5, y3 + 1.5, 'Training only: Anchored PPO / GAE', fontsize=5.4, fontweight='bold', color=C_INK, va='top', zorder=5)
    bg.text(64.5, y3 + 5.2, 'Safe multi-profile BC + DAgger init\nTrust-region clip 0.14 · GAE λ = 0.95',
            fontsize=4.6, color=C_INK2, va='top', linespacing=1.28, zorder=5)
    flow_node(bg, 122.5, y3, 55.0, h3, 'Direct 3D action → PD servo',
              r'$\Delta\mathbf{p}_t = 1.10\,\mathbf{z}_t / \sqrt{1+\|\mathbf{z}_t\|^2}$ mm' + '\n0.5 s policy → 0.1 s servo execution',
              fc=F_CORAL, ec=C_CORAL, accent_bar=C_CORAL, tsize=5.4, bsize=4.6)

    # Clean orthogonal wiring
    # Row 1 -> Row 2
    arrow(bg, 30.0, y1 + h1 + 0.3, 30.0, y2 - 0.5, color=C_BLUE, lw=0.75)
    arrow(bg, 90.0, y1 + h1 + 0.3, 90.0, y2 - 0.5, color=C_BLUE, lw=0.75)
    arrow(bg, 150.0, y1 + h1 + 0.3, 150.0, y2 - 0.5, color=C_BLUE, lw=0.75)
    # Cross-bus from Ego & Debris into CNN+PointNet (clean hairline elbow at y=26.3)
    bg.plot([90.0, 36.0], [26.3, 26.3], color=C_BLUE, lw=0.55, zorder=4)
    arrow(bg, 36.0, 26.3, 36.0, y2 - 0.5, color=C_BLUE, lw=0.55, head=1.8)
    bg.plot([150.0, 96.0], [26.3, 26.3], color=C_TEAL, lw=0.55, zorder=4)
    arrow(bg, 96.0, 26.3, 96.0, y2 - 0.5, color=C_TEAL, lw=0.55, head=1.8)

    # Row 2 horizontal: CNN+PointNet -> Dynamics -> Actor
    arrow(bg, 57.8, y2 + h2 / 2.0, 62.1, y2 + h2 / 2.0, color=C_BLUE, lw=0.8)
    arrow(bg, 117.8, y2 + h2 / 2.0, 122.1, y2 + h2 / 2.0, color=C_BLUE, lw=0.8)

    # Row 2 -> Row 3
    arrow(bg, 150.0, y2 + h2 + 0.3, 150.0, y3 - 0.5, color=C_CORAL, lw=0.8)
    arrow(bg, 30.0, y2 + h2 + 0.3, 30.0, y3 - 0.5, color=C_INK3, lw=0.65, ls='--')
    arrow(bg, 57.8, y3 + h3 / 2.0, 62.1, y3 + h3 / 2.0, color=C_INK3, lw=0.65, ls='--')
    # PPO gradient back up to Actor (clean L-path in gap x=120.0)
    bg.plot([117.8, 120.0, 120.0], [y3 + h3 / 2.0, y3 + h3 / 2.0, y2 + h2 - 3.5], color=C_INK3, lw=0.65, ls='--', zorder=4)
    arrow(bg, 120.0, y2 + h2 - 3.5, 122.2, y2 + h2 - 3.5, color=C_INK3, lw=0.65, ls='--', head=1.8)

    # Compact legend strip for Panel a
    bg.plot([3.0, 10.0], [74.0, 74.0], color=C_BLUE, lw=0.9)
    bg.text(11.5, 74.0, 'Deployable camera-only inference path', fontsize=4.9, color=C_INK2, va='center')
    bg.plot([73.0, 80.0], [74.0, 74.0], color=C_INK3, lw=0.8, ls='--')
    bg.text(81.5, 74.0, 'Training-only PPO / GAE update', fontsize=4.9, color=C_INK2, va='center')
    rbox(bg, 134.0, 72.5, 3.6, 3.0, fc=F_TEAL, ec=C_TEAL, lw=0.6, r=0.4)
    bg.text(139.0, 74.0, 'Frozen calibrated dynamics', fontsize=4.9, color=C_INK2, va='center')

    hrule(bg, 2.0, 178.0, 79.0)

    # =========================================================================
    # Panel b: Multi-seed RL validation curves (y = 82.0 .. 165.0)
    # =========================================================================
    panel_header(bg, 'b', 'Multi-seed RL learning effectiveness', 2.0, 81.8)
    axb = add_ax(fig, H, 13.0, 91.0, 69.5, 57.5, spines=True, grid='y')

    def load_val_curve(base_dir: Path, seeds: tuple[int, ...]):
        curves = []
        for s in seeds:
            sd = base_dir / f'seed_{s}'
            pts = []
            for vf in sorted(sd.glob('validation_*_routes.json')):
                step_k = int(vf.stem.split('_')[1]) / 1000.0
                d = json.loads(vf.read_text())
                s28 = sum(r['ending'] == 'success' for r in d['28'])
                s48 = sum(r['ending'] == 'success' for r in d['48'])
                n_tot = len(d['28']) + len(d['48'])
                pts.append((step_k, 100.0 * (s28 + s48) / n_tot))
            pts.sort()
            curves.append((s, np.array([p[0] for p in pts]), np.array([p[1] for p in pts])))
        return curves

    hol_curves = load_val_curve(HOLLOW_DIR, (61251, 61252, 61253))
    axi_curves = load_val_curve(AXIAL_DIR / 'forks', (62251, 62252, 62253))

    csv_b = []
    # Plot hollow-ring 3-seed curves + mean/sd band
    gx_h = np.linspace(0.0, 300.0, 61)
    hy_interp = np.array([np.interp(gx_h, xs, ys) for _, xs, ys in hol_curves])
    for s, xs, ys in hol_curves:
        axb.plot(xs, ys, color=C_BLUE, lw=0.65, alpha=0.35, zorder=3)
        csv_b.extend([[f'standard_s{s}', f'{x:.1f}', f'{y:.2f}'] for x, y in zip(xs, ys)])
    hm, hsd = hy_interp.mean(0), hy_interp.std(0)
    axb.fill_between(gx_h, hm - hsd, hm + hsd, color=C_BLUE, alpha=0.14, lw=0, zorder=2)
    axb.plot(gx_h, hm, color=C_BLUE, lw=1.4, label='Multi-scale CNN-PPO (standard, 3 seeds)', zorder=5)
    # Mark peak best checkpoint
    best_h_x, best_h_y = 152.9, 59.38
    axb.plot(best_h_x, best_h_y, 'o', ms=3.4, mfc='white', mec=C_BLUE, mew=1.0, zorder=7)

    # Plot axial-core 3-seed curves + mean/sd band
    gx_a = np.linspace(0.0, 97.0, 40)
    ay_interp = np.array([np.interp(gx_a, xs, ys) for _, xs, ys in axi_curves])
    for s, xs, ys in axi_curves:
        axb.plot(xs, ys, color=C_TEAL, lw=0.65, alpha=0.40, zorder=3)
        csv_b.extend([[f'axial_s{s}', f'{x:.1f}', f'{y:.2f}'] for x, y in zip(xs, ys)])
    am, asd = ay_interp.mean(0), ay_interp.std(0)
    axb.fill_between(gx_a, am - asd, am + asd, color=C_TEAL, alpha=0.15, lw=0, zorder=2)
    axb.plot(gx_a, am, color=C_TEAL, lw=1.4, label='Multimodal CNN-PPO (axial-core, 3 seeds)', zorder=6)
    axb.plot(76.6, 60.94, 'D', ms=3.3, mfc='white', mec=C_TEAL, mew=1.0, zorder=7)

    # Reference baselines
    axb.axhline(50.52, color=C_INK2, lw=0.8, ls='--', zorder=4)
    axb.text(302.0, 49.6, 'Single-frame CNN (50.5%)', fontsize=4.8, color=C_INK2, ha='right', va='top')
    axb.axhline(28.12, color=C_INK3, lw=0.75, ls=':', zorder=4)
    axb.text(302.0, 27.1, 'Scratch dense PPO (28.1%)', fontsize=4.8, color=C_INK3, ha='right', va='top')

    axb.set_xlim(-5, 310)
    axb.set_ylim(20, 66)
    axb.set_yticks([25, 35, 45, 55, 65])
    axb.set_xlabel('Training decisions (×10³)', fontsize=6.0, labelpad=2.5)
    axb.set_ylabel('Validation safe success (%, n = 192)', fontsize=6.0, labelpad=2.5)
    axb.legend(loc='lower right', bbox_to_anchor=(0.99, 0.25), fontsize=4.7, handlelength=1.5, labelspacing=0.35)
    write_csv(out, 'fig2b_validation_curves', ['series', 'decisions_k', 'val96_safe_pct'], csv_b)

    # =========================================================================
    # Panel c: Representation ablation (left) + Predictor uncertainty (right)
    # =========================================================================
    panel_header(bg, 'c', 'Representation ablation & uncertainty calibration', 88.5, 81.8)

    # --- c1: Representation ablation bar chart on 768 test routes @ 48 obstacles ---
    hs = json.loads((HOLLOW_DIR / 'summary.json').read_text())
    r24_seeds = [100.0 * s / 768.0 for s in hs['ray24_aggregate']['test']['48']['safe_per_seed']]
    ppo_seeds = [100.0 * s / 768.0 for s in hs['aggregate']['test']['48']['safe_per_seed']]
    ab_items = [
        ('Scratch\nPPO', 100.0 * 252 / 768.0, None, '#CBD5E1'),
        ('24-ray\nPPO', float(np.mean(r24_seeds)), r24_seeds, '#94A3B8'),
        ('1-frame\nCNN', 100.0 * 349 / 768.0, None, '#64748B'),
        ('MS-CNN\nBC', 100.0 * 437 / 768.0, None, C_SKY),
        ('MS-CNN\nDAgger', 100.0 * 441 / 768.0, None, '#3B82C4'),
        ('MS-CNN\nPPO', float(np.mean(ppo_seeds)), ppo_seeds, C_BLUE),
    ]

    axc = add_ax(fig, H, 98.5, 91.0, 44.5, 57.5, spines=True, grid='y')
    xs_c = np.arange(len(ab_items))
    for i, (lab, val_m, s_pts, col) in enumerate(ab_items):
        axc.bar(i, val_m, width=0.62, color=col, edgecolor='none', zorder=3)
        if s_pts is not None:
            sd = float(np.std(s_pts, ddof=1))
            axc.errorbar(i, val_m, yerr=sd, color=C_INK, lw=0.7, capsize=1.8, capthick=0.6, zorder=5)
            jitter = np.linspace(-0.14, 0.14, len(s_pts))
            axc.scatter(i + jitter, s_pts, s=7.5, fc='white', ec=C_INK, lw=0.5, zorder=6)
        y_txt = (val_m + float(np.std(s_pts, ddof=1)) + 1.8) if s_pts is not None else (val_m + 1.4)
        axc.text(i, y_txt, f'{val_m:.1f}', fontsize=4.8, ha='center', va='bottom',
                 fontweight='bold' if i == 5 else 'normal', color=C_INK, zorder=7)

    axc.axhline(100.0 * 447 / 768.0, color=C_CORAL, lw=0.75, ls='--', zorder=4)
    axc.text(0.05, 59.6, 'Hybrid base (58.2%)', fontsize=4.5, color=C_CORAL, ha='left', va='bottom', fontweight='bold')
    axc.set_xticks(xs_c)
    axc.set_xticklabels([x[0] for x in ab_items], fontsize=4.6)
    axc.set_ylim(0, 72)
    axc.set_yticks([0, 20, 40, 60])
    axc.set_ylabel('Safe success @ 48 debris (%, n = 768)', fontsize=5.7, labelpad=2.0)

    write_csv(out, 'fig2c_ablation', ['model', 'safe_48_pct', 'seed_values'], [
        [lab.replace('\n', ' '), f'{val_m:.2f}', '' if s_pts is None else ';'.join(f'{v:.2f}' for v in s_pts)]
        for lab, val_m, s_pts, _ in ab_items
    ])

    # --- c2 (Top-right): Predictor 2σ coverage calibration (real Phase D4 data) ---
    pr = json.loads((RLR_DIR / 'predictor/predictor_report.json').read_text())
    pm = json.loads((RLR_DIR / 'predictor/predictor_report_mse.json').read_text())

    axd1 = add_ax(fig, H, 151.5, 91.0, 26.0, 26.5, spines=True, grid='y')
    covs = [pr['coverage_2sigma_ls'] * 100.0, pm['coverage_2sigma_ensemble'] * 100.0, pr['coverage_2sigma_ensemble'] * 100.0]
    cols_d = ['#94A3B8', C_AMBER, C_TEAL]
    axd1.bar([0, 1, 2], covs, width=0.58, color=cols_d, zorder=3)
    axd1.axhline(95.0, color=C_CRIMSON, lw=0.7, ls='--', zorder=4)
    axd1.text(0.0, 97.5, '95% nominal', fontsize=4.2, color=C_CRIMSON, ha='left', va='bottom')
    for i, cv in enumerate(covs):
        axd1.text(i, cv + 2.8, f'{cv:.1f}%', fontsize=4.4, ha='center', va='bottom',
                  fontweight='bold' if i == 2 else 'normal', color=C_INK)
    axd1.set_xticks([0, 1, 2])
    axd1.set_xticklabels(['LS', 'Spread\nσ', 'NLL\nσ'], fontsize=4.6)
    axd1.set_ylim(0, 114)
    axd1.set_yticks([0, 50, 100])
    axd1.set_ylabel('2σ cov. (%)', fontsize=5.3, labelpad=1.5)

    # --- c2 (Bottom-right): μ / σ predictive uncertainty distribution ---
    axd2 = add_ax(fig, H, 151.5, 127.0, 26.0, 21.5, spines=True, grid=None)
    xs_g = np.linspace(-0.35, 0.35, 240)
    sig_sp = pm['sigma_mean_mm']   # 0.016 mm
    sig_nll = pr['sigma_mean_mm']  # 0.100 mm
    sig_emp = pr['rmse_ensemble_mm']  # 0.139 mm
    pdf_nll = np.exp(-0.5 * (xs_g / sig_nll) ** 2)
    pdf_emp = np.exp(-0.5 * (xs_g / sig_emp) ** 2)
    pdf_sp = np.exp(-0.5 * (xs_g / max(sig_sp, 0.025)) ** 2)
    axd2.fill_between(xs_g, 0, pdf_nll, color=C_TEAL, alpha=0.22, zorder=2)
    axd2.plot(xs_g, pdf_nll, color=C_TEAL, lw=1.1, label='NLL σ', zorder=4)
    axd2.plot(xs_g, pdf_emp, color=C_INK, lw=0.8, ls='--', label='RMSE', zorder=5)
    axd2.plot(xs_g, pdf_sp, color=C_AMBER, lw=0.9, label='Spread', zorder=3)
    axd2.set_xlim(-0.32, 0.32)
    axd2.set_ylim(0, 1.28)
    axd2.set_xticks([-0.2, 0.0, 0.2])
    axd2.set_yticks([])
    axd2.set_xlabel('Residual Δx − μ (mm)', fontsize=5.1, labelpad=1.5)
    axd2.set_title('Predictive μ ± σ', fontsize=5.2, fontweight='bold', color=C_INK, pad=2.0)
    axd2.legend(loc='upper right', fontsize=4.0, handlelength=1.0, borderaxespad=0.1, labelspacing=0.2)

    bg.text(151.0, 156.5, f"RMSE {pr['rmse_ensemble_mm']:.3f} mm vs LS {pr['rmse_ls_mm']:.3f} mm",
            fontsize=4.4, color=C_INK2, ha='left', va='top')

    write_csv(out, 'fig2c_predictor', ['fit', 'rmse_mm', 'mae_mm', 'coverage_2sigma', 'sigma_mean_mm', 'gate'], [
        ['online_ls', pr['rmse_ls_mm'], pr['mae_ls_mm'], pr['coverage_2sigma_ls'], '', 'REF'],
        ['ensemble_spread', pm['rmse_ensemble_mm'], pm['mae_ensemble_mm'], pm['coverage_2sigma_ensemble'], pm['sigma_mean_mm'], 'FAIL'],
        ['ensemble_nll', pr['rmse_ensemble_mm'], pr['mae_ensemble_mm'], pr['coverage_2sigma_ensemble'], pr['sigma_mean_mm'], 'PASS'],
    ])

    caption = """
Fig. 2 | Unified perception-prediction-policy architecture, multi-seed learning dynamics and ablations.
a, End-to-end computation graph of the pure-continuous local controller. Multi-scale biplane lumen masks (3-frame
coarse + high-resolution fovea), 26-direction stereo corridor rays, command-aligned drift estimates and peak-unmixed
5-slot debris tracks enter decoupled multi-scale CNN and 4-head ego-relational PointNet encoders. A frozen
action-conditioned NLL dynamics ensemble (RMSE 0.139 mm, 2-sigma coverage 89.0%, 0.07 ms per decision) and camera
kinematic clearance evaluator inform an 8-mode continuous proposal head and neural mode scorer, directly outputting
a bounded 3D displacement Delta p_t (<= 1.10 mm) without external candidate menus, guides or rules. Dashed grey
arrows indicate training-only anchored trust-region PPO / GAE updates after safe BC and DAgger initialization.
b, Independent 96-route validation curves (192 episodes per checkpoint) across three training seeds for both the
standard dynamic-obstacle benchmark (blue; mean rising from 52.1% to 57.1%, peak seed 59.4%) and the repaired
axial-core micro-thrombus benchmark (teal; peak seed 60.9%), outperforming single-frame CNN (50.5%) and scratch
dense-reward PPO (28.1%).
c, Left: representation and training-stage ablation on 768 held-out test routes at 48 obstacles (mean +/- s.d.
over 3 seeds with individual seed markers), where pure-continuous multi-scale CNN-PPO reaches 59.2% +/- 1.1%,
surpassing the hybrid discrete QR-DQN + PPO baseline (58.2%). Right: Phase D4 uncertainty calibration gate showing
2-sigma empirical coverage (top) and normalized predictive residual densities (bottom), contrasting under-dispersed
ensemble spread (sigma = 0.016 mm, 6.7% coverage) against calibrated NLL variance (sigma = 0.100 mm, 89.0% coverage).
"""
    save_figure(fig, out, 'fig2', caption)
