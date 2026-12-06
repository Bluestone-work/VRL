"""Shared Nature Machine Intelligence visual system, typography, palette, and layout helpers."""
from __future__ import annotations

import csv
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

if hasattr(os, 'sched_getaffinity'):
    _a = os.sched_getaffinity(0) - {6, 7}
    if _a:
        os.sched_setaffinity(0, _a)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = Path('/home/wj/桌面')


def _resolve_dir(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


V5_CACHE = _resolve_dir(ROOT / 'research/figures/NMI_v5/_cache', DESKTOP / 'VRL_NMI_figures_v5/_cache')
CFG_DIR = ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS'
CRD_DIR = ROOT / 'research/NMI_V3/COORDINATION_RESULTS'
RLR_DIR = ROOT / 'research/NMI_V3/RL_RESULTS'
HOLLOW_DIR = _resolve_dir(
    ROOT / 'research/NMI_V3/CONTINUOUS_PPO_RESULTS/双目CNN模仿学习_纯连续PPO三种子_20261205',
    DESKTOP / '血管导航_RL训练图与日志/双目CNN模仿学习_纯连续PPO三种子_20261205',
)
AXIAL_DIR = _resolve_dir(
    ROOT / 'research/NMI_V3/CONTINUOUS_PPO_RESULTS/轴心封锁动态障碍_纯连续PPO_20261205',
    DESKTOP / '血管导航_RL训练图与日志/轴心封锁动态障碍_纯连续PPO_20261205',
)

MM = 1.0 / 25.4
PAGE_W = 180.0  # Standard Nature double-column width in mm

# Nature / Okabe-Ito colorblind-safe publication palette
C_BLUE = '#0072B2'      # Proposed / primary learned method / Cluster 1
C_TEAL = '#009E73'      # Safe success / axial-core CNN-PPO / Cluster 3
C_CORAL = '#D55E00'     # Accent / shield / target / Cluster 2
C_PURPLE = '#7B4EA3'    # Cluster 4 / secondary learning
C_AMBER = '#E69F00'     # Warning / detour / pulsatile
C_SKY = '#56B4E9'       # Flow / weak steady / secondary highlight
C_CRIMSON = '#C0392B'   # Failure / collision / threshold alert

C_INK = '#111827'       # Primary dark ink
C_INK2 = '#4B5563'      # Secondary slate ink
C_INK3 = '#6B7280'      # Muted caption / axis ink
C_SPINE = '#374151'     # Axis spine stroke
C_GRID = '#E5E7EB'      # Hairline grid
C_RULE = '#D1D5DB'      # Subtle section divider
C_VESSEL = '#D4DCE6'    # Vessel lumen fill
C_VESSEL_EDGE = '#9AA7B8'
C_TARGET = '#D55E00'

# Soft diagram fills (high lightness, low saturation for clean print contrast)
F_BLUE = '#EDF5FB'
F_TEAL = '#ECF8F4'
F_CORAL = '#FDF3EC'
F_PURPLE = '#F4EFFA'
F_AMBER = '#FEF8EB'
F_GRAY = '#F3F4F6'
F_LIGHT = '#F9FAFB'

CLUSTER_COLORS = [C_BLUE, C_CORAL, C_TEAL, C_PURPLE]
BASE_GREYS = ['#9CA3AF', '#6B7280', '#4B5563']


def configure_nmi_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 6.0,
        'axes.labelsize': 6.2,
        'axes.titlesize': 6.6,
        'xtick.labelsize': 5.5,
        'ytick.labelsize': 5.5,
        'legend.fontsize': 5.5,
        'axes.linewidth': 0.55,
        'xtick.major.width': 0.50,
        'ytick.major.width': 0.50,
        'xtick.major.size': 2.0,
        'ytick.major.size': 2.0,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'axes.edgecolor': C_SPINE,
        'xtick.color': C_INK2,
        'ytick.color': C_INK2,
        'axes.labelcolor': C_INK,
        'text.color': C_INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'legend.frameon': False,
        'axes.unicode_minus': False,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Liberation Sans',
        'mathtext.it': 'Liberation Sans:italic',
        'mathtext.bf': 'Liberation Sans:bold',
        'mathtext.cal': 'Liberation Sans',
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


configure_nmi_style()


def new_page(height_mm: float):
    """Create a white Nature 180 mm double-column figure with a mm coordinate canvas."""
    fig = plt.figure(figsize=(PAGE_W * MM, height_mm * MM), facecolor='white')
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0.0, PAGE_W)
    bg.set_ylim(height_mm, 0.0)
    bg.axis('off')
    bg.set_zorder(0)
    return fig, bg, height_mm


def panel_header(bg, letter: str, title: str, x: float, y: float):
    """Nature-style bold lowercase panel letter + clean title (no enclosing frame)."""
    bg.text(x, y, letter, fontsize=8.5, fontweight='bold', color='#000000',
            ha='left', va='top', zorder=10)
    if title:
        bg.text(x + 4.4, y + 0.45, title, fontsize=6.8, fontweight='bold',
                color=C_INK, ha='left', va='top', zorder=10)


def hrule(bg, x0: float, x1: float, y: float, color=C_RULE, lw=0.45):
    bg.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)


def vrule(bg, x: float, y0: float, y1: float, color=C_RULE, lw=0.45):
    bg.plot([x, x], [y0, y1], color=color, lw=lw, zorder=1)


def rbox(bg, x: float, y: float, w: float, h: float, fc='white', ec=C_RULE,
         lw=0.55, r=1.0, z=2, ls='-'):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={r}',
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, mutation_aspect=1.0,
    )
    bg.add_patch(patch)
    return patch


def flow_node(bg, x: float, y: float, w: float, h: float, title: str, body: str = '',
              fc=F_BLUE, ec=C_BLUE, lw=0.6, tsize=5.6, bsize=4.9, r=1.2, z=3,
              accent_bar: str | None = None):
    """Clean Nature schematic node with optional left/top accent stripe."""
    rbox(bg, x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, z=z)
    if accent_bar:
        rbox(bg, x, y, 1.3, h, fc=accent_bar, ec='none', lw=0, r=0.4, z=z + 0.2)
    pad_x = 2.6 if accent_bar else 1.8
    if body:
        bg.text(x + pad_x, y + 1.5, title, fontsize=tsize, fontweight='bold',
                color=C_INK, ha='left', va='top', zorder=z + 1)
        bg.text(x + pad_x, y + 5.1, body, fontsize=bsize, color=C_INK2,
                ha='left', va='top', linespacing=1.28, zorder=z + 1)
    else:
        bg.text(x + w / 2.0, y + h / 2.0, title, fontsize=tsize, fontweight='bold',
                color=C_INK, ha='center', va='center', zorder=z + 1)


def arrow(bg, x0: float, y0: float, x1: float, y1: float, color=C_INK2,
          lw=0.65, ls='-', z=5, rad=0.0, head=2.4):
    bg.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f'-|>,head_width={head / 5.5:.2f},head_length={head / 3.8:.2f}',
        mutation_scale=4.5, color=color, lw=lw, ls=ls, zorder=z,
        shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}',
    ))


def add_ax(fig, height_mm: float, x: float, y: float, w: float, h: float,
           spines: bool = True, grid: str | None = 'y'):
    """Place a Matplotlib axes at exact millimetre coordinates (top-left origin)."""
    ax = fig.add_axes([x / PAGE_W, 1.0 - (y + h) / height_mm, w / PAGE_W, h / height_mm])
    ax.set_zorder(5)
    ax.patch.set_alpha(0.0)
    if spines:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(C_SPINE)
        ax.spines['bottom'].set_color(C_SPINE)
        ax.spines['left'].set_linewidth(0.55)
        ax.spines['bottom'].set_linewidth(0.55)
    else:
        for s in ax.spines.values():
            s.set_visible(False)
    if grid:
        ax.grid(axis=grid, color=C_GRID, lw=0.45, linestyle='-')
        ax.set_axisbelow(True)
    ax.tick_params(labelsize=5.4, length=2.0, width=0.5, pad=1.8, colors=C_INK2)
    return ax


def write_csv(out: Path, name: str, header: list[str], rows: list):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save_figure(fig, out: Path, name: str, caption: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg'):
        fig.savefig(out / f'{name}.{ext}')
    fig.savefig(out / f'{name}.png', dpi=600)
    (out / f'{name}_caption.txt').write_text(caption.strip() + '\n', encoding='utf-8')
    plt.close(fig)


def boot_ci(values, B: int = 10000, seed: int = 0):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, (B, len(arr))).mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def load_v3_runs(path: Path | None = None):
    path = path or (CFG_DIR / 'test_runs.jsonl')
    arms = defaultdict(dict)
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if 'error' not in r:
            arms[r['arm']][r['base_task_hash']] = r
    return arms


def load_v3_tasks(split: str = 'test'):
    return {t['base_task_hash']: t for t in json.loads((CFG_DIR / f'tasks_{split}.json').read_text())['tasks']}


def load_cached_trace(filename: str):
    p = V5_CACHE / filename
    return json.loads(gzip.decompress(p.read_bytes()))


def scene_and_graph(task_doc: dict):
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from marl.v3.scene import BaseTask, SceneBuilder
    from marl.v3.vessel_graph import VesselGraph
    sb = SceneBuilder(BaseTask(**task_doc))
    return sb, VesselGraph(sb.probe)


def principal_plane(g):
    ext = np.ptp(g.points, axis=0)
    a, b = np.argsort(ext)[::-1][:2]
    return int(min(a, b)), int(max(a, b))


def draw_vessel_tree(ax, g, a0: int, a1: int, fill=C_VESSEL, edge=C_VESSEL_EDGE,
                     lw_scale: float = 2.0, z: int = 1):
    """Draw tapered vessel tree with crisp outer wall contour and soft lumen interior."""
    pts, rad = g.points, g.radius
    rmax = max(float(rad.max()), 1e-6)
    for i, nb in enumerate(g.env.tree.station_graph):
        for j, _ in nb:
            if j <= i:
                continue
            w_in = lw_scale * (0.5 * (rad[i] + rad[j]) / rmax) * 2.1 + 0.55
            ax.plot(pts[[i, j], a0], pts[[i, j], a1], color=edge, lw=w_in + 0.55,
                    solid_capstyle='round', zorder=z)
            ax.plot(pts[[i, j], a0], pts[[i, j], a1], color=fill, lw=w_in,
                    solid_capstyle='round', zorder=z + 0.2)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_quadrotor_icon(ax, cx: float, cy: float, s: float = 1.0, color: str = C_BLUE):
    """Draw a minimal crisp vector quadrotor icon for the aerial-swarm transfer panel."""
    d = 0.65 * s
    for dx, dy in ((-d, -d), (d, -d), (-d, d), (d, d)):
        ax.plot([cx, cx + dx], [cy, cy + dy], color=color, lw=0.7, zorder=4)
        ax.add_patch(plt.Circle((cx + dx, cy + dy), 0.34 * s, fc='white', ec=color, lw=0.6, zorder=5))
    ax.add_patch(plt.Circle((cx, cy), 0.26 * s, fc=color, ec='white', lw=0.4, zorder=6))
