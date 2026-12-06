"""NMI figure set v5: the six figures laid out strictly on the frame of ~/桌面/VRL_NMI_图片布置.pptx.

Every panel box, letter, title and caption slot is placed at the millimetre position the pptx uses
(slide 180.0 x 164.4 mm, one slide per figure). Panel titles keep the pptx wording.

Where the frame asks for data that exists, the panel is filled from research/NMI_V3/. Where the frame
asks for data that no registered run has produced, the panel keeps the pptx placeholder text and is
stamped with the phase that would produce it -- the frame is reproduced, the number is not invented.

usage: make_nmi_figures_v5.py --out ~/桌面/VRL_NMI_figures_v5 [--only fig1,fig3]
"""
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_nmi_figures_v3 import (BASE, CL, GRID, INK, INK2, INK3, MM, PROPOSED, TARGET,  # noqa: E402
                                         VESSEL, clean, config_from, draw_config, draw_tree, load_runs,
                                         plane, scene_for, val, write_csv)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

CFG = ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS'
CRD = ROOT / 'research/NMI_V3/COORDINATION_RESULTS'
RLR = ROOT / 'research/NMI_V3/RL_RESULTS'
PAGE_W, PAGE_H = 180.0, 164.4
PURSUIT_BAR = dict(success=.825, safe_success=.625, T_last=135.7)       # RL_RESULTS/eval_baseline.jsonl
FIGS = {}
SOFT, WARN, DEAD = '#eef3f8', '#f0c04a', '#dfe3e9'


def page():
    """A figure the exact size of a pptx slide, plus a millimetre canvas to draw the frame on."""
    fig = plt.figure(figsize=(PAGE_W * MM, PAGE_H * MM))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, PAGE_W); bg.set_ylim(PAGE_H, 0)
    bg.axis('off'); bg.set_zorder(0)
    return fig, bg


def rect(bg, x, y, w, h, fc='none', ec=INK3, lw=.5, r=.8, z=1, ls='-'):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                                mutation_aspect=1))


def txt(bg, x, y, s, size=5.2, color=INK, weight='normal', ha='left', va='top', z=4, **kw):
    return bg.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, **kw)


def head(bg, n, title):
    """'Fig. N' + figure title + the rule under it, at the pptx positions."""
    txt(bg, 3.5, 7.0, f'Fig. {n}', size=9.5, weight='bold', color='#000', va='center')
    txt(bg, 27.0, 7.0, title, size=9.0, weight='bold', color=INK, va='center')
    bg.plot([3.6, 176.4], [12.0, 12.0], color=INK, lw=.8, zorder=2)


def panel(bg, letter, title, x, y, w, h, rule_w=None):
    """Panel frame, bold letter and pptx panel title with the thin rule under it."""
    rect(bg, x, y, w, h, fc='#fcfdfe', ec=INK3, lw=.55)
    txt(bg, x + 2.0, y + 1.6 + 2.5, letter, size=8.0, weight='bold', color='#000', va='center')
    txt(bg, x + 7.5, y + 1.6 + 2.5, title, size=6.4, color=INK, va='center')
    rw = rule_w if rule_w is not None else w - 4.0
    bg.plot([x + 2.0, x + 2.0 + rw], [y + 7.2, y + 7.2], color=GRID, lw=.5, zorder=2)


def tbox(bg, x, y, w, h, title, sub='', fc=SOFT, ec=INK3, tsize=5.0, ssize=4.4, lw=.5):
    """One flow-chart box: bold-ish title line, rule, sub-caption -- the pptx box idiom."""
    rect(bg, x, y, w, h, fc=fc, ec=ec, lw=lw)
    txt(bg, x + .8, y + 1.0, title, size=tsize, color=INK, weight='bold')
    if sub:
        bg.plot([x + .7, x + w - .7], [y + 4.4, y + 4.4], color=GRID, lw=.4, zorder=3)
        txt(bg, x + .8, y + 5.2, sub, size=ssize, color=INK2)


def arrow(bg, x0, y0, x1, y1, color=INK2, lw=.6, ls='-', z=3, rad=0., head=2.2):
    bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f'-|>,head_width={head / 6:.2f},'
                                 f'head_length={head / 4:.2f}', mutation_scale=4.5, color=color,
                                 lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=f'arc3,rad={rad}'))


def dax(fig, x, y, w, h, frame=False):
    """A data axes placed by millimetre on the pptx grid."""
    a = fig.add_axes([x / PAGE_W, 1 - (y + h) / PAGE_H, w / PAGE_W, h / PAGE_H])
    a.set_zorder(5); a.patch.set_alpha(0)
    if not frame:
        for s in a.spines.values():
            s.set_visible(False)
    a.tick_params(labelsize=4.4, length=1.6, width=.4, pad=1.2, colors=INK2)
    return a


def nodata(bg, x, y, w, h, ppt_text, phase, detail=''):
    """Keep the pptx placeholder and say which phase would fill it. No invented numbers."""
    rect(bg, x, y, w, h, fc=DEAD, ec=INK3, lw=.5, ls=(0, (2.4, 1.6)))
    cx, cy = x + w / 2, y + h / 2
    txt(bg, cx, cy - 2.6, ppt_text, size=4.8, color=INK2, ha='center', va='center')
    txt(bg, cx, cy + 1.4, phase, size=4.4, color='#b4791a', ha='center', va='center', weight='bold')
    if detail:
        txt(bg, cx, cy + 4.6, detail, size=4.0, color=INK2, ha='center', va='center')


def tag(bg, x, y, s, fc=WARN, tc='#000', size=4.0):
    """Small status chip, used where the frame promises more than the data supports."""
    w = sum(1.42 if ord(ch) > 0x2e80 else .78 for ch in s) * size / 4.0 + 2.4
    rect(bg, x, y, w, 3.4, fc=fc, ec='none', r=1.2, z=4)
    txt(bg, x + w / 2, y + 1.7, s, size=size, color=tc, ha='center', va='center', z=5)
    return w


def cfg_summary():
    return json.loads((CFG / 'test_summary.json').read_text())


def crd_summary():
    return json.loads((CRD / 'test_summary.json').read_text())


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def tasks(split='test'):
    return json.loads((CFG / f'tasks_{split}.json').read_text())['tasks']


def save(fig, out, name, caption):
    for ext in ('pdf', 'svg'):
        fig.savefig(out / f'{name}.{ext}')
    fig.savefig(out / f'{name}.png', dpi=400)
    (out / f'{name}_caption.txt').write_text(caption.strip() + '\n')
    plt.close(fig)


def fig1(out):
    """pptx slide 1: 算法框架与控制闭环. Schematic; panel a renders a real frozen-test scene."""
    runs = load_runs(CFG / 'test_runs.jsonl')
    tk = {t['base_task_hash']: t for t in tasks('test')}
    ok = [h for h, r in runs['proposed'].items() if r['configuration']['n'] == 3
          and tk[h]['task']['anatomy'] == 'coronary_lm_bifurcation']
    pick = sorted(ok)[0]
    task = tk[pick]
    sb, g = scene_for(task['task'])
    a0, a1 = plane(g)
    fig, bg = page()
    head(bg, 1, '算法框架与控制闭环')

    panel(bg, 'a', '三维血管多病灶任务与局部成像', 3.6, 14.2, 172.8, 62.2, rule_w=168.8)
    rect(bg, 7.5, 24.2, 109.3, 46.0, fc='white', ec=INK3, lw=.5)
    ax = dax(fig, 8.3, 24.9, 107.7, 44.6)
    draw_config(ax, g, sb, runs['proposed'][pick], a0, a1, lw=1.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.axis('off')
    txt(bg, 13.0, 66.4, f"三维血管 / 多病灶导航渲染 · {task['task']['anatomy']} · "
        f"{len(sb.targets)} 目标 · N = 3 · {len(g.points)} stations", size=4.6, color=INK2)

    rect(bg, 120.0, 24.2, 52.8, 29.0, fc='white', ec=INK3, lw=.5)
    txt(bg, 122.0, 25.9, 'Local sensing', size=5.4, weight='bold')
    bg.plot([121.7, 170.8], [29.7, 29.7], color=GRID, lw=.5, zorder=3)
    axs = dax(fig, 122.0, 30.4, 48.8, 16.6)                     # estimator schematic, to scale in mm
    axs.set_xlim(0, 48.8); axs.set_ylim(16.6, 0); axs.axis('off')
    axs.add_patch(FancyBboxPatch((3, 4.4), 42, 7.6, boxstyle='round,pad=0,rounding_size=3.4',
                                 fc='#eaf1fa', ec=VESSEL, lw=1.0))
    axs.plot(14.5, 8.2, 'o', ms=5.0, mfc=CL[0], mec='white', mew=.6)
    axs.plot(31.0, 8.2, 'o', ms=5.0, mfc=CL[1], mec='white', mew=.6)
    axs.annotate('', xy=(29.6, 8.2), xytext=(16.0, 8.2),
                 arrowprops=dict(arrowstyle='<|-|>', color=INK, lw=.6, shrinkA=0, shrinkB=0))
    axs.text(22.7, 6.2, 'd ≥ 2 mm', fontsize=4.2, ha='center', color=INK)
    for yy in (5.6, 10.8):
        axs.annotate('', xy=(44, yy), xytext=(38, yy),
                     arrowprops=dict(arrowstyle='-|>', color=VESSEL, lw=.5, shrinkA=0, shrinkB=0))
    axs.text(41.0, 13.4, 'flow', fontsize=4.0, ha='center', color=VESSEL)
    axs.text(1.0, 2.4, 'image estimate: pose, flow, spacing', fontsize=4.2, color=INK2)
    txt(bg, 123.0, 48.5, '运动估计 / 流向 / 距离', size=5.0, color=INK)

    rect(bg, 120.0, 56.2, 52.8, 14.0, fc='white', ec=INK3, lw=.5)
    txt(bg, 120.8, 57.6, 'Task & cluster legend', size=5.4, weight='bold')
    bg.plot([121.3, 171.5], [61.1, 61.1], color=GRID, lw=.5, zorder=3)
    for i in range(3):
        bg.plot([122.6 + i * 16.8], [63.4], marker='^', ms=3.4, mfc=CL[i], mec='white', mew=.4, zorder=4)
        txt(bg, 124.6 + i * 16.8, 63.4, f'cluster {i + 1} 路由', size=4.1, color=INK2, va='center')
    bg.plot([122.6], [66.3], marker='o', ms=3.4, mfc=TARGET, mec='white', mew=.4, zorder=4)
    txt(bg, 124.6, 66.3, 'delivery target', size=4.1, color=INK2, va='center')
    bg.plot([145.4], [66.3], marker='s', ms=3.0, mfc=INK, mec='white', mew=.4, zorder=4)
    txt(bg, 147.4, 66.3, 'catheter root', size=4.1, color=INK2, va='center')
    txt(bg, 122.0, 68.9, '集群编号 / 目标编号 / 路由颜色', size=3.8, color=INK3, va='center')

    COL = [(3.6, 'b', '全局规划与协调', 7.4, [
        (89.2, 13.0, '术前几何与多目标', 'Blood vessel map / targets'),
        (109.1, 14.3, '测地分配 + 路由追踪', 'Assign clusters and routes'),
        (130.2, 17.4, '固定 TPG 时序协调', '通行顺序 · 等待/释放状态')]),
        (61.8, 'c', '预测辅助 PPO 决策', 65.4, [
            (89.2, 13.6, '可用观测与任务上下文', '历史状态 · 路由 · 几何'),
            (109.3, 14.1, '冻结运动预测器', '候选位移 μ · 不确定性 σ'),
            (129.7, 17.6, '共享循环 PPO 策略', '候选评分 → 方向/速度指令')]),
        (120.0, 'd', '安全执行与反馈', 123.6, [
            (89.2, 13.6, 'TPG 等待检查', '授权通过 / 保持等待'),
            (109.3, 15.7, '安全与执行器约束', '壁面 · 间距 · 指令限幅'),
            (130.3, 17.1, '执行 → 新状态观测', '下一帧位姿与局部流场')])]
    for px, letter, ptitle, bx, boxes in COL:
        panel(bg, letter, ptitle, px, 79.1, 56.4, 77.1, rule_w=52.4)
        bw = 48.7 if letter == 'b' else (48.8 if letter == 'c' else 49.0)
        for k, (by, bh, t, s) in enumerate(boxes):
            fc = '#f6f1fb' if letter == 'c' else SOFT
            tbox(bg, bx, by, bw, bh, t, s, fc=fc)
            if k:
                arrow(bg, bx + bw / 2, boxes[k - 1][0] + boxes[k - 1][1], bx + bw / 2, by - .4)
    txt(bg, 61.0, 136.6, '路由/TPG', size=4.2, color=INK2, ha='center', va='center')
    arrow(bg, 56.1, 138.9, 65.0, 138.9)                              # b -> c
    txt(bg, 119.0, 136.6, 'u$_t$', size=5.0, color=INK2, ha='center', va='center')
    arrow(bg, 114.2, 138.9, 123.2, 138.9)                            # c -> d
    arrow(bg, 148.1, 147.4, 148.1, 151.4, color=INK3)                # feedback loop
    bg.plot([148.1, 31.8], [151.4, 151.4], color=INK3, lw=.6, ls=(0, (2.2, 1.6)), zorder=3)
    arrow(bg, 31.8, 151.4, 31.8, 147.6, color=INK3)
    txt(bg, 124.0, 150.6, '反馈（下一决策周期）', size=4.4, color=INK2, va='bottom')
    tag(bg, 66.0, 152.4, 'PPO 未达 pursuit 基线 · Fig. 2b')

    write_csv(out, 'fig1a_scene', ['field', 'value'],
              [['base_task_hash', pick], ['anatomy', task['task']['anatomy']],
               ['n_targets', task['task']['n_targets']], ['flow_mode', task['task']['flow_mode']],
               ['pattern', task['task']['pattern']], ['obstacles', task['task']['obstacles']],
               ['planner_n', runs['proposed'][pick]['configuration']['n']],
               ['stations', len(g.points)]])
    save(fig, out, 'fig1', """
Fig. 1 | 算法框架与控制闭环 (frame: VRL_NMI_图片布置.pptx slide 1).
a, The task and what the local estimator sees. The render is one frozen-test scene
(coronary_lm_bifurcation, base_task_hash """ + pick[:12] + """), drawn with the configuration the graph
planner chose for it: N = 3 clusters, release stations (triangles), per-cluster routes (colours) and
delivery targets. The spacing constraint d_safe = 2 mm and the flow direction are the quantities the
estimator supplies each 0.5 s decision step.
b-d, The three stages of one decision cycle, as registered: the global layer plans configuration and
passage order before deployment (b); the local layer scores candidate commands with a frozen
action-conditioned motion predictor (c); the executed command passes the passage gate, the wall and
spacing guards and the actuator limit, and the new image estimate closes the loop (d).
Status: b and d are the configuration used for every result in this figure set. The PPO policy in c is
implemented and its predictor passes the registered D4 gate, but at the budgets run so far the learned
policy does not reach the rule-based pursuit controller it replaces (Fig. 2b); all navigation results
in Figs. 3-5 use the rule-based local controller.
""")


FIGS['fig1'] = fig1


def fig2(out):
    """pptx slide 2: 预测与策略的统一网络. Panel a schematic; b and c from the Phase D/E runs."""
    fig, bg = page()
    head(bg, 2, '预测与策略的统一网络')
    panel(bg, 'a', '冻结预测器与 PPO Actor–Critic 的贯通计算图', 3.6, 14.2, 172.8, 100.0, rule_w=168.8)
    BLUE, GREY = '#dbe8f7', '#f1f2f4'
    tbox(bg, 8.0, 25.3, 51.0, 13.2, '可部署观测', '运动/指令历史 H · 地图/路由 C', fc=BLUE)
    tbox(bg, 66.0, 25.3, 48.0, 13.2, '动作候选集 U$_k$', '局部候选指令与轨迹计划 (K = 9)', fc=BLUE)
    tbox(bg, 121.0, 25.3, 50.5, 13.2, '候选动作有效性', '几何约束与 validity mask', fc=BLUE)
    tbox(bg, 8.0, 45.0, 50.7, 18.0, '历史 + 上下文编码', 'GRU / MLP → 状态向量 s$_t$', fc=BLUE)
    tbox(bg, 66.0, 45.0, 48.0, 18.0, '动作条件化运动预测器',
         'Ensemble (3) · 冻结 · μ$_k$ / σ$_k$\nRMSE 0.139 mm · 2σ 覆盖 0.890\n0.07 ms / decision', fc='#e4f4ec')
    tbox(bg, 66.0, 69.5, 48.0, 15.5, '预测增强候选特征 f$_k$', '预测轨迹 / 间距 / 进展', fc=BLUE)
    tbox(bg, 8.0, 70.0, 50.7, 15.0, 'Value network V(s$_t$)', '训练期价值估计', fc=GREY)
    tbox(bg, 121.0, 65.0, 50.5, 19.8, 'Actor 候选融合评分',
         '[s$_t$, f$_k$] → masked logits\n训练 sampling / 部署 argmax', fc=BLUE)
    tbox(bg, 121.0, 89.4, 50.5, 14.8, '动作输出 → 安全执行', '策略动作 u$_t$ → 下一状态', fc=BLUE)
    tbox(bg, 8.0, 90.0, 105.2, 14.0, '仅训练：PPO / GAE / 奖励 / Actor–Value 参数更新',
         'clip 0.2 · GAE λ 0.95 · 3.2–4.3k transitions / iteration', fc=GREY, ec=INK3)
    BL = '#2a78d6'
    arrow(bg, 33.5, 38.5, 33.5, 44.6, color=BL)                      # obs -> encoder
    arrow(bg, 90.0, 38.5, 90.0, 44.6, color=BL)                      # candidates -> predictor
    arrow(bg, 90.0, 63.0, 90.0, 69.1, color=BL)                      # predictor -> features
    arrow(bg, 58.7, 54.0, 65.6, 54.0, color=BL)                      # s_t -> predictor
    arrow(bg, 114.4, 77.2, 120.6, 77.2, color=BL)                    # f_k -> actor
    arrow(bg, 146.2, 38.5, 146.2, 64.6, color=BL)                    # mask -> actor
    arrow(bg, 33.5, 63.0, 33.5, 69.6, color=INK3, ls=(0, (2.2, 1.6)))
    arrow(bg, 146.2, 84.8, 146.2, 89.0, color=BL)
    bg.plot([113.6, 117.4, 117.4], [97.0, 97.0, 77.2], color=INK3, lw=.6, ls=(0, (2.2, 1.6)), zorder=3)
    bg.plot([58.7, 62.0, 62.0], [77.5, 77.5, 97.0], color=INK3, lw=.6, ls=(0, (2.2, 1.6)), zorder=3)
    arrow(bg, 62.0, 97.0, 66.0, 97.0, color=INK3, ls=(0, (2.2, 1.6)))
    txt(bg, 8.0, 107.0, '灰色虚线：训练反馈  |  蓝色：预测与推理主链路  |  预测器在训练与部署中均冻结',
        size=4.8, color=INK2)

    panel(bg, 'b', 'RL 学习有效性', 3.6, 116.6, 84.0, 41.8, rule_w=74.0)
    axb = dax(fig, 16.0, 125.4, 68.0, 18.0, frame=True)
    rows = []
    for tag_, path, col, ls in [('pilot 40 it, s0', 'pilots/train_full_s0.jsonl', CL[0], ':'),
                                ('pilot 40 it, s1', 'pilots/train_full_s1.jsonl', CL[0], ':'),
                                ('pilot 40 it, s2', 'pilots/train_full_s2.jsonl', CL[0], ':'),
                                ('budget 200 it, s0', 'budget/train_full_s0.jsonl', CL[3], '-'),
                                ('budget 200 it, s1', 'budget/train_full_s1.jsonl', CL[3], '-')]:
        p = RLR / path
        if not p.exists():
            continue
        d = jl(p)
        x = np.cumsum([r['transitions'] for r in d]) / 1e3
        y = np.array([r['success'] for r in d]) * 100
        k = 9
        ys = np.convolve(y, np.ones(k) / k, mode='valid')
        axb.plot(x[k - 1:], ys, color=col, lw=.8, ls=ls, zorder=4)
        rows += [[tag_, f'{xx:.1f}', f'{yy:.4f}'] for xx, yy in zip(x, y)]
    axb.axhline(PURSUIT_BAR['success'] * 100, color=INK, lw=.8, ls=(0, (3, 1.6)), zorder=5)
    axb.text(axb.get_xlim()[1] * .99, 84.5, 'pursuit baseline 82.5%', fontsize=4.2, ha='right',
             va='bottom', color=INK)
    ge = defaultdict(list)
    for f, lab in [('eval_full.jsonl', 40), ('eval_budget_it100.jsonl', 100), ('eval_budget_it200.jsonl', 200)]:
        for r in jl(RLR / f):
            if 'error' in r or r['arm'] == 'pursuit' or r['arm'] == 'fixed0':
                continue
            ge[(lab, r['arm'])].append(bool(r['executed']['success']))
    def cum_k(it, arm):
        """Cumulative transitions (x10^3) of the log the evaluated checkpoint came from."""
        if it == 40:
            src = RLR / f'pilots/train_full_s{arm[-1]}.jsonl'
        else:
            src = RLR / f'budget/train_full_s{arm[-1] if arm.startswith("full_it200") else 0}.jsonl'
        d = jl(src)[:it]
        return sum(r['transitions'] for r in d) / 1e3

    for (it, arm), v in sorted(ge.items()):
        axb.plot(cum_k(it, arm), 100 * np.mean(v), 'D', ms=2.6, mfc='white', mec=CL[1],
                 mew=.7, zorder=6, clip_on=False)
    axb.set_ylim(0, 100); axb.set_xlabel('Training transitions (×10³)', fontsize=4.8, labelpad=1.4)
    clean(axb, grid='y')
    for s in ('top', 'right'):
        axb.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        axb.spines[s].set_color(INK3); axb.spines[s].set_linewidth(.5)
    txt(bg, 7.0, 128.4, 'Success\n(%)', size=4.8, color=INK2)
    txt(bg, 7.0, 150.4, '实线：200 迭代预算（2 seeds）；点线：40 迭代注册预算（3 seeds）；9 点滑动平均。'
        '\n菱形：该 checkpoint 在 120 个固定 draw 上的贪婪评估。没有一条达到基线。',
        size=4.1, color=INK2)
    write_csv(out, 'fig2b_training', ['run', 'transitions_k', 'success'], rows)

    panel(bg, 'c', '预测模块贡献与不确定性', 90.0, 116.6, 86.4, 41.8, rule_w=76.4)
    axc = dax(fig, 100.0, 125.4, 37.0, 18.0, frame=True)
    gs_ = {k: v for k, v in ge.items()}
    full40 = [np.mean([x for a, x in [(a, np.mean(v)) for (i, a), v in gs_.items() if i == 40]])]
    f40 = [np.mean(v) for (i, a), v in gs_.items() if i == 40]
    f200 = [np.mean(v) for (i, a), v in gs_.items() if i == 200]
    bars = [('pursuit\n(rule)', PURSUIT_BAR['success'] * 100, BASE, ''),
            ('w pred\n40 it, n=3', 100 * float(np.mean(f40)), CL[0], f'{min(f40)*100:.0f}–{max(f40)*100:.0f}'),
            ('w pred\n200 it, n=2', 100 * float(np.mean(f200)), CL[3], f'{min(f200)*100:.0f}–{max(f200)*100:.0f}')]
    axc.bar([0, 1, 2], [b[1] for b in bars], color=[b[2] for b in bars], width=.62, zorder=4)
    axc.bar([3], [100], width=.62, fc='none', ec=INK3, lw=.5, ls=(0, (2.2, 1.4)), zorder=3)
    axc.text(3, 50, '未运行\nPhase F', ha='center', va='center', fontsize=4.0, color='#b4791a',
             fontweight='bold', zorder=5)
    bars = bars + [('w/o pred', None, None, '')]
    for i, b in enumerate(bars):
        if b[1] is not None:
            axc.text(i, b[1] + 2.0, f'{b[1]:.1f}', ha='center', fontsize=4.2, color=INK, zorder=5)
    axc.axhline(PURSUIT_BAR['success'] * 100, color=INK, lw=.7, ls=(0, (3, 1.6)), zorder=5)
    axc.set_xticks(range(4)); axc.set_xticklabels([b[0] for b in bars], fontsize=3.9)
    axc.set_ylim(0, 100); clean(axc, grid='y')
    for s in ('top', 'right'):
        axc.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        axc.spines[s].set_color(INK3); axc.spines[s].set_linewidth(.5)
    txt(bg, 91.5, 128.4, 'Success\n(%)', size=4.8, color=INK2)
    txt(bg, 92.0, 150.4, 'RL / w/o pred / w pred：w pred 两种预算，n = seeds，柱 = 均值；'
        '\nw/o pred 只有 1 seed 的训练日志、没有贪婪评估，留空。', size=4.1, color=INK2)

    rect(bg, 140.0, 125.0, 34.4, 32.0, fc='white', ec=INK3, lw=.5)
    txt(bg, 141.5, 126.2, '预测分布示意 · 2σ 覆盖率', size=4.8, weight='bold')
    pr = json.loads((RLR / 'predictor/predictor_report.json').read_text())
    pm = json.loads((RLR / 'predictor/predictor_report_mse.json').read_text())
    axd = dax(fig, 146.0, 131.0, 26.5, 12.4, frame=True)
    labs = ['LS', 'spread σ', 'NLL σ']
    cov = [pr['coverage_2sigma_ls'], pm['coverage_2sigma_ensemble'], pr['coverage_2sigma_ensemble']]
    axd.bar(range(3), [c * 100 for c in cov], color=[BASE, WARN, CL[2]], width=.62, zorder=4)
    axd.axhline(95, color=INK, lw=.7, ls=(0, (3, 1.6)), zorder=5)
    axd.text(-.45, 98, 'gate 0.95', fontsize=3.7, ha='left', va='bottom', color=INK)
    for i, c in enumerate(cov):
        inside = c > .6
        axd.text(i, c * 100 - 12 if inside else c * 100 + 3, f'{c:.2f}', ha='center', fontsize=4.0,
                 color='white' if inside else INK, zorder=6)
    axd.set_xticks(range(3)); axd.set_xticklabels(labs, fontsize=3.9)
    axd.set_ylim(0, 118); axd.set_yticks([0, 50, 100]); clean(axd, grid='y')
    for s in ('top', 'right'):
        axd.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        axd.spines[s].set_color(INK3); axd.spines[s].set_linewidth(.5)
    txt(bg, 141.5, 147.4, f"RMSE {pr['rmse_ensemble_mm']:.3f} mm / 位移均值 {pr['displacement_mean_mm']:.3f} mm"
        f"\nσ 均值 {pr['sigma_mean_mm']:.3f} mm（spread 版 {pm['sigma_mean_mm']:.3f} mm）"
        f"\nμ / σ 可视化", size=3.9, color=INK2)
    write_csv(out, 'fig2c_predictor', ['fit', 'rmse_mm', 'mae_mm', 'coverage_2sigma', 'sigma_mean_mm',
                                           'gate'],
              [['online least squares', pr['rmse_ls_mm'], pr['mae_ls_mm'], pr['coverage_2sigma_ls'], '', ''],
               ['ensemble, member spread', pm['rmse_ensemble_mm'], pm['mae_ensemble_mm'],
                pm['coverage_2sigma_ensemble'], pm['sigma_mean_mm'], 'FAIL'],
               ['ensemble, learned variance', pr['rmse_ensemble_mm'], pr['mae_ensemble_mm'],
                pr['coverage_2sigma_ensemble'], pr['sigma_mean_mm'], 'PASS']])

    save(fig, out, 'fig2', """
Fig. 2 | 预测与策略的统一网络 (frame: VRL_NMI_图片布置.pptx slide 2).
a, The registered computation graph. Observations, the K = 9 candidate commands and the geometric
validity mask enter a shared encoder; a frozen action-conditioned ensemble predicts each candidate's
displacement with a learned variance; the actor scores [s_t, f_k] into masked logits (sampling during
training, argmax at deployment); the chosen command is passed to the safety layer. The predictor is
frozen in both training and deployment, so the gradient path (grey dashed) touches actor and critic only.
b, Learning effectiveness, Phase E. Training success against cumulative transitions (9-iteration moving
mean): dotted = the registered pilot budget (40 iterations x 12 episodes, 3 seeds, about 200k
transitions); solid = the 5x budget-sensitivity run (200 iterations, 2 seeds, about 800k). Diamonds are
the greedy evaluation of each checkpoint on the same 120 fixed episode draws as the baseline. The dashed
line is the rule-based pursuit controller on those draws (82.5% success). No run reaches it: 52.5-58.3%
at the registered budget, 50.8% and 68.3% at 5x. Policy entropy is still falling at the last iteration
of every run, so these curves measure the budget, not the architecture.
c, Predictor contribution and uncertainty. Left: greedy success of the rule-based controller and of the
learned policy at both budgets (range over seeds annotated). The w/o-predictor ablation has one training
seed and no greedy evaluation, so its slot is left empty rather than filled -- Phase F is suspended
until a budget that reaches the baseline is found. Right: the registered D4 calibration gate. The
member-spread uncertainty covers 6.7% of outcomes at 2 sigma and fails; the learned variance covers
89.0% and passes, at RMSE 0.139 mm against a mean displacement of 0.246 mm over the 0.5 s horizon.
""")


FIGS['fig2'] = fig2



def traced(task_doc, row, cache, **kw):
    """Re-execute one frozen-test run with the trace on (same executor and arguments as Phase B);
    cached as gzip JSON so a figure rebuild does not re-simulate. Returns (summary, trace)."""
    import gzip
    if cache.exists():
        d = json.loads(gzip.decompress(cache.read_bytes()))
        return d['summary'], d['trace']
    from marl.v3.execute import run_configuration
    from marl.v3.scene import BaseTask, SceneBuilder
    sb = SceneBuilder(BaseTask(**task_doc['task']))
    summary, trace = run_configuration(sb, config_from(row), record_trace=True, **kw)
    sb.close()
    keep = {k: summary.get(k) for k in ('success', 'safe_success', 'T_last_deadline_scored_s', 'target_coverage',
                                        'wall_contact_robot_s', 'obstacle_contact_robot_s', 'failure_reason',
                                        'spacing_violation_pair_s', 'lost_any')}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps(dict(summary=keep, trace=trace)).encode()))
    return keep, trace


def spine(ax, ylabel=None, size=4.6):
    clean(ax, grid='y')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_visible(True); ax.spines[s].set_color(INK3); ax.spines[s].set_linewidth(.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=size, color=INK2, labelpad=1.5)


ANAT_ORDER = None


def anatomy_split():
    """9 RL-training anatomies (T1-T9), 5 whole-class held-out (U1-U5), as frozen in
    configs/evaluation_splits.json (navigation_dataset_v1); HCC portal kept apart as the pptx asks."""
    sp = json.loads((ROOT / 'configs/evaluation_splits.json').read_text())['navigation_dataset_v1']
    return list(sp['train_anatomies']), list(sp['holdout_test_anatomies'])


def fig3(out):
    """pptx slide 3: 多血管场景与跨解剖泛化."""
    runs = load_runs(CFG / 'test_runs.jsonl')
    tk = {t['base_task_hash']: t for t in tasks('test')}
    fig, bg = page()
    head(bg, 3, '多血管场景与跨解剖泛化')
    panel(bg, 'a', '解剖多样性与任务场景构造', 3.6, 14.2, 172.8, 49.7, rule_w=168.8)
    SHOW = [('mca_m1_lvo', '脑动脉分叉'), ('coronary_lm_bifurcation', '冠脉分叉'), ('ica_siphon', '颈内动脉'),
            ('renal_artery', '肾动脉'), ('femoropopliteal_pad', '股–腘动脉')]
    for i, (an, cn) in enumerate(SHOW):
        x = 7.4 + i * 26.2
        rect(bg, x, 25.0, 24.8, 32.8, fc='white', ec=INK3, lw=.5)
        h = sorted(h for h in runs['proposed'] if tk[h]['task']['anatomy'] == an)[0]
        sb, g = scene_for(tk[h]['task'])
        a0, a1 = plane(g)
        ax = dax(fig, x + .8, 25.8, 23.2, 25.6)
        draw_tree(ax, g, a0, a1, lw=1.1)
        T = g.points[sb.targets]
        ax.plot(T[:, a0], T[:, a1], 'o', ms=2.4, mfc=TARGET, mec='white', mew=.3, zorder=6)
        if len(sb.particles):
            P = np.asarray(sb.particles)
            ax.plot(P[:, a0], P[:, a1], '.', ms=1.2, color=INK3, zorder=5)
        r = g.points[sb.root_station]
        ax.plot(r[a0], r[a1], 's', ms=2.2, mfc=INK, mec='white', mew=.3, zorder=7)
        ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')
        sb.probe.close()
        txt(bg, x + 12.4, 54.5, cn, size=5.0, ha='center', va='center')
    T_ = tasks('test')
    rect(bg, 140.3, 25.0, 32.6, 32.8, fc=SOFT, ec=INK3, lw=.5)
    txt(bg, 141.5, 26.4, '仿真场景因子（冻结测试集）', size=4.8, weight='bold')
    bg.plot([141.0, 172.2], [30.6, 30.6], color=GRID, lw=.4, zorder=3)
    nan = len({t['task']['anatomy'] for t in T_})
    lines = [f'{nan} 解剖 × 3 血流模式', '（弱稳态 / 强稳态 / 脉动）', '× 目标数 m ∈ {2, 3, 4, 5}',
             '× 2 目标分布（分散 / 聚集）', f'障碍颗粒 8 个 / 场景（固定）', f'= {len(T_)} 个基础任务',
             'N 由全局层选择：1–4']
    for k, s in enumerate(lines):
        txt(bg, 141.5, 32.0 + k * 3.2, s, size=4.3, color=INK2)
    tag(bg, 141.5, 54.0, 'ppt 写的 72 组 / 4 档障碍 ≠ V3', size=3.6)
    txt(bg, 7.4, 59.4, '完整 9 + 5 解剖图谱、HCC 门静脉应用场景与生成参数 → Extended Data', size=4.6, color=INK2)


    panel(bg, 'b', '解剖级安全导航结果：训练解剖（9） vs 整类留出（5）', 3.6, 66.5, 172.8, 56.9, rule_w=168.8)
    TR, HO = anatomy_split()
    cols = TR + HO
    txt(bg, 6.6, 76.4, '解剖编号', size=5.0, color=INK)
    rect(bg, 39.0, 75.9, 85.0, 5.5, fc='#e4eefa', ec='none', r=.6)
    txt(bg, 81.5, 78.65, '训练解剖  T1–T9', size=5.0, ha='center', va='center')
    rect(bg, 126.0, 75.9, 45.0, 5.5, fc='#fbe9dd', ec='none', r=.6)
    txt(bg, 148.5, 78.65, '未见解剖 U1–U5', size=5.0, ha='center', va='center')
    import matplotlib as mpl
    ROWS = [('Safe success (%)', 'safe_success', 100., mpl.colormaps['Greens'], (0, 100), '{:.0f}'),
            ('Task completion (%)', 'target_coverage', 100., mpl.colormaps['Blues'], (0, 100), '{:.0f}'),
            ('Wall / obstacle contact', 'contact', 1., mpl.colormaps['Oranges'], (0, 40), '{:.1f}')]
    by = defaultdict(list)
    for h, r in runs['proposed'].items():
        by[tk[h]['task']['anatomy']].append(r['executed'])
    csv_rows = []
    for j, an in enumerate(cols):
        x = 38.6 + j * 9.55
        lab = f'T{j + 1}' if j < len(TR) else f'U{j - len(TR) + 1}'
        txt(bg, x + 3.9, 84.3, lab, size=4.8, ha='center', va='center', weight='bold')
        ex = by[an]
        vals = {'safe_success': np.mean([e['safe_success'] for e in ex]),
                'target_coverage': np.mean([e['target_coverage'] for e in ex]),
                'contact': np.mean([e['wall_contact_robot_s'] + e['obstacle_contact_robot_s'] for e in ex])}
        csv_rows.append([lab, an, len(ex)] + [f'{vals[k]:.4f}' for k in ('safe_success', 'target_coverage', 'contact')])
        for i, (rl, key, sc, cm, (lo, hi), fmt) in enumerate(ROWS):
            y = 87.8 + i * 10.5
            v = vals[key] * sc
            f = .15 + .75 * min(max((v - lo) / (hi - lo), 0), 1)
            rect(bg, x, y, 7.8, 6.3, fc=cm(f), ec='white', lw=.4, r=.5, z=2)
            txt(bg, x + 3.9, y + 3.15, fmt.format(v), size=4.4, ha='center', va='center',
                color='white' if f > .62 else INK)
    for i, (rl, *_r) in enumerate(ROWS):
        txt(bg, 6.7, 87.8 + i * 10.5 + 3.15, rl, size=4.9, va='center')
    txt(bg, 6.7, 115.0, 'Contact = 壁面 + 障碍接触 robot·s。每格 n = 8 个冻结测试任务（3 血流 × 4 目标数 × 2 分布中抽样），'
        '方法 = 全局层 + pursuit 局部控制器。\n' + '  '.join(f'T{j + 1} {an}' for j, an in enumerate(TR)) + '\n'
        + '  '.join(f'U{j + 1} {an}' for j, an in enumerate(HO)), size=3.6, color=INK2)
    tag(bg, 126.0, 69.0, '图搜索规划器无训练；学习策略的跨解剖评估 Phase G 未运行', size=3.6)
    write_csv(out, 'fig3b_anatomy', ['column', 'anatomy', 'n', 'safe_success', 'target_coverage',
                                         'contact_robot_s'], csv_rows)

    panel(bg, 'c', '代表性导航过程（成功 / 受阻 / 失败）', 3.6, 125.4, 172.8, 33.4, rule_w=168.8)
    ex = {h: r['executed'] for h, r in runs['proposed'].items()}
    n_of = {h: r['configuration']['n'] for h, r in runs['proposed'].items()}
    ok = sorted((h for h in ex if ex[h]['safe_success'] and n_of[h] >= 2),
                key=lambda h: ex[h]['T_last_deadline_scored_s'])
    blk = sorted((h for h in ex if ex[h]['success'] and not ex[h]['safe_success'] and n_of[h] >= 2),
                 key=lambda h: -(ex[h]['wall_contact_robot_s'] + ex[h]['obstacle_contact_robot_s']))
    bad = sorted((h for h in ex if not ex[h]['success'] and n_of[h] >= 2),
                 key=lambda h: ex[h]['target_coverage'])
    CASES = [('Successful navigation', ok[len(ok) // 2], CL[2]), ('Obstacle detour', blk[len(blk) // 3], WARN),
             ('Failure / timeout', bad[len(bad) // 2], '#d64545')]
    cache = out / '_cache'
    meta = []
    for k, (name, h, oc) in enumerate(CASES):
        x = 7.1 + k * 55.5
        rect(bg, x, 135.1, 53.0, 19.9, fc='white', ec=oc, lw=.9)
        summ, trace = traced(tk[h], runs['proposed'][h], cache / f'fig3c_{h[:16]}.json.gz')
        sb, g = scene_for(tk[h]['task'])
        a0, a1 = plane(g)
        ax = dax(fig, x + .6, 135.6, 30.0, 14.2)
        draw_tree(ax, g, a0, a1, lw=1.0)
        if len(sb.particles):
            P = np.asarray(sb.particles); ax.plot(P[:, a0], P[:, a1], '.', ms=1.0, color=INK3, zorder=4)
        pos = np.asarray([f['pos'] for f in trace]); act = np.asarray([f['active'] for f in trace], bool)
        wall = np.asarray([f['wall'] for f in trace], float)
        for c in range(pos.shape[1]):
            m = act[:, c]
            if m.any():
                ax.plot(pos[m, c, a0], pos[m, c, a1], color=CL[c], lw=1.3, zorder=5, solid_capstyle='round')
                hit = m & (wall[:, c] > 0)
                ax.plot(pos[hit, c, a0], pos[hit, c, a1], 'x', ms=1.8, mew=.5, color='#d64545', zorder=6)
                last = np.flatnonzero(m)[-1]
                ax.plot(pos[last, c, a0], pos[last, c, a1], 'o', ms=1.8, mfc=CL[c], mec='white', mew=.3, zorder=8)
        arr = summ.get('per_target_arrived') or tk_arrived(runs['proposed'][h])
        T = g.points[sb.targets]
        for j, pt in enumerate(T):
            got = bool(arr[j]) if j < len(arr) else False
            ax.plot(pt[a0], pt[a1], 'o', ms=2.8, mfc=TARGET if got else 'white', mec=TARGET if got else '#d64545',
                    mew=.6, zorder=7)
        live = pos[act]
        box = np.vstack([live[:, [a0, a1]], T[:, [a0, a1]]])
        lo, hi = box.min(0), box.max(0); pad = .12 * (hi - lo).max() + 1.0
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')
        sb.probe.close()
        e = runs['proposed'][h]['executed']
        nt = len(sb.targets); got = int(round(e['target_coverage'] * nt))
        info = (f"{tk[h]['task']['anatomy']}\nN = {n_of[h]} · {tk[h]['task']['flow_mode']}\n"
                f"目标 {got}/{nt}\nT_last {e['T_last_deadline_scored_s']:.0f} s\n"
                f"接触 {e['wall_contact_robot_s'] + e['obstacle_contact_robot_s']:.1f} robot·s"
                + (f"\n原因 {e['failure_reason']}" if e['failure_reason'] else ''))
        txt(bg, x + 31.6, 136.2, info, size=3.7, color=INK2, linespacing=1.25)
        rect(bg, x + .5, 150.0, 52.0, 4.2, fc=oc, ec='none', r=.6, z=3)
        txt(bg, x + 26.5, 152.1, name, size=4.8, ha='center', va='center', weight='bold',
            color='white' if oc != WARN else '#000')
        meta.append([name, h, tk[h]['task']['anatomy'], n_of[h], e['success'], e['safe_success'], got, nt,
                     e['T_last_deadline_scored_s'], e['wall_contact_robot_s'], e['obstacle_contact_robot_s'],
                     e['failure_reason']])
    txt(bg, 7.1, 156.0, '彩线 = 各集群实测轨迹（终点圆点），实心靶点 = 已送达，空心红圈 = 未送达，红 × = 壁面接触时刻；'
        '视野按轨迹放大，边框颜色与底条区分三种结局。',
        size=3.8, color=INK2)
    write_csv(out, 'fig3c_cases', ['case', 'base_task_hash', 'anatomy', 'n', 'success', 'safe_success',
                                       'targets_got', 'targets', 'T_last_s', 'wall_contact', 'obstacle_contact',
                                       'failure_reason'], meta)
    save(fig, out, 'fig3', """
Fig. 3 | 多血管场景与跨解剖泛化 (frame: VRL_NMI_图片布置.pptx slide 3).
a, Five of the 15 frozen-test anatomies (catheter root square, delivery targets orange, flow-borne
obstacle particles grey) and the factors that generated the 120 base tasks: 15 anatomies x 3 flow
regimes x m in {2, 3, 4, 5} targets x 2 target patterns, 8 obstacle particles per scene, N chosen by
the global layer (1-4). The pptx frame lists 72 groups with 4 obstacle levels and N = 1/2/3; that was
the legacy navigation_dataset_v1 design and is not what V3 ran.
b, Per-anatomy results of the proposed hierarchy (graph planner + rule-based pursuit local controller)
on the frozen test set, n = 8 tasks per anatomy. Columns follow the frozen navigation_dataset_v1 split
(9 RL-training anatomies T1-T9, 5 whole-class held-out U1-U5); HCC portal is kept for Extended Data.
The graph planner has no trained parameters, so for this method the T/U split is a grouping, not a
generalisation test; the generalisation test of the learned local policy (Phase G) has not run. With
n = 8 per cell, one task moves a percentage by 12.5 points.
c, Three executed episodes from the same test set, re-run with the trace on (identical executor and
arguments as the reported run): one contact-free success, one success with wall contact, one timeout.
Filled targets were delivered, hollow red ones were not; orange dots mark wall-contact samples.
""")


def tk_arrived(row):
    return row['executed'].get('per_target_arrived') or []


FIGS['fig3'] = fig3


def replay(task, cache, n_fixed=None, **runkw):
    """Plan and execute one scene variant the way run_configuration_experiments.py does for the
    'proposed' arm (n_fixed pins N as the fixedN arms do). Illustration only: these variants are not
    in the frozen test set and are never pooled with its statistics. Returns (summary, trace, cfg)."""
    import gzip
    if cache.exists():
        d = json.loads(gzip.decompress(cache.read_bytes()))
        return d['summary'], d['trace'], d['cfg']
    from marl.v3.configuration import Planner
    from marl.v3.execute import run_configuration
    sb, g = scene_for(task)
    pl = Planner(g, sb.targets, sb.root_station, seed=int(task['seed']) % 100000)
    cfg = pl.solve(method='proposed', n_fixed=n_fixed)
    summary, trace = run_configuration(sb, cfg, record_trace=True, **runkw)
    keep = {k: summary.get(k) for k in ('success', 'safe_success', 'T_last_deadline_scored_s', 'target_coverage',
                                        'wall_contact_robot_s', 'obstacle_contact_robot_s', 'failure_reason',
                                        'spacing_violation_pair_s', 'min_inter_cluster_distance_mm',
                                        'tpg_hold_robot_s', 'shield_intervention_steps', 'per_target_arrived')}
    c = cfg.to_dict()
    sb.close()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps(dict(summary=keep, trace=trace, cfg=c), default=float).encode()))
    return keep, trace, c


def draw_run(ax, g, sb, trace, cfg, a0, a1, zoom=True, lw=1.2):
    draw_tree(ax, g, a0, a1, lw=1.0)
    pos = np.asarray([f['pos'] for f in trace]); act = np.asarray([f['active'] for f in trace], bool)
    for c in range(pos.shape[1]):
        m = act[:, c]
        if m.any():
            ax.plot(pos[m, c, a0], pos[m, c, a1], color=CL[c % len(CL)], lw=lw, zorder=5, solid_capstyle='round')
    for c, s in enumerate(cfg['release_stations']):
        q = g.points[s]; ax.plot(q[a0], q[a1], '^', ms=3.0, mfc=CL[c % len(CL)], mec='white', mew=.4, zorder=7)
    T = g.points[sb.targets]
    ax.plot(T[:, a0], T[:, a1], 'o', ms=2.6, mfc=TARGET, mec='white', mew=.4, zorder=6)
    if zoom and act.any():
        box = np.vstack([pos[act][:, [a0, a1]], T[:, [a0, a1]]])
        lo, hi = box.min(0), box.max(0); pad = .1 * (hi - lo).max() + 1.0
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')


def boot_ci(x, B=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    return float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def pair_min(trace):
    """Per-frame minimum distance between active clusters and the pair that attains it."""
    pos = np.asarray([f['pos'] for f in trace]); act = np.asarray([f['active'] for f in trace], bool)
    n = pos.shape[1]
    dmin = np.full(len(trace), np.nan); pair = np.zeros((len(trace), 2), int)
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


def fig4(out):
    """pptx slide 4: 血流扰动与动态避碰仿真."""
    from marl.v3.scene import FLOW_MODES
    runs = load_runs(CFG / 'test_runs.jsonl')
    tk = {t['base_task_hash']: t for t in tasks('test')}
    fig, bg = page()
    head(bg, 4, '血流扰动与动态避碰仿真')
    cache = out / '_cache'

    panel(bg, 'a', '相同场景下的三种流场（配对评估）', 3.6, 14.2, 172.8, 43.2, rule_w=168.8)
    base = sorted(h for h, r in runs['proposed'].items() if tk[h]['task']['anatomy'] == 'carotid_bifurcation'
                  and r['configuration']['n'] >= 2)[0]
    bt = dict(tk[base]['task'])
    LAB = {'weak': 'Weak steady', 'strong': 'Strong steady', 'pulsatile': 'Pulsatile   nominal'}
    rows4a = []
    for i, fm in enumerate(('weak', 'strong', 'pulsatile')):
        x = 7.7 + i * 55.1
        rect(bg, x, 25.0, 52.4, 26.9, fc='white', ec=INK3, lw=.5)
        task = dict(bt, flow_mode=fm)
        summ, trace, cfg = replay(task, cache / f'fig4a_{base[:12]}_{fm}.json.gz')
        sb, g = scene_for(task); a0, a1 = plane(g)
        ax = dax(fig, x + .8, 25.6, 30.5, 20.8)
        draw_run(ax, g, sb, trace, cfg, a0, a1)
        sb.probe.close()
        verdict = '安全成功' if summ['safe_success'] else ('成功（有接触）' if summ['success'] else '失败')
        info = (f"N = {cfg['n']}\n目标 {int(round(summ['target_coverage'] * len(sb.targets)))}/{len(sb.targets)}\n"
                f"T_last {summ['T_last_deadline_scored_s']:.0f} s\n接触 {summ['wall_contact_robot_s']:.1f} robot·s\n"
                f"最小间距 {summ['min_inter_cluster_distance_mm']:.2f} mm\n{verdict}")
        txt(bg, x + 32.6, 26.6, info, size=3.9, color=INK2, linespacing=1.3)
        txt(bg, x + 1.0, 49.0, f"{LAB[fm]}   {FLOW_MODES[fm][0]:g} mm/s", size=4.9, va='center')
        rows4a.append([fm, FLOW_MODES[fm][0], cfg['n'], summ['success'], summ['safe_success'],
                       summ['T_last_deadline_scored_s'], summ['wall_contact_robot_s'],
                       summ['min_inter_cluster_distance_mm']])
    tag(bg, 7.7, 53.0, '同一几何 / 目标 / 障碍，仅换流场并重新规划；示意重放，不计入 c、d 的统计', size=3.6)
    write_csv(out, 'fig4a_flow_replay', ['flow_mode', 'inlet_mm_s', 'n', 'success', 'safe_success', 'T_last_s',
                                             'wall_contact', 'min_pair_mm'], rows4a)

    panel(bg, 'b', '局部避碰关键帧与执行时序严格同步', 3.6, 59.9, 172.8, 60.9, rule_w=168.8)
    cand = [h for h, r in runs['proposed'].items() if r['configuration']['n'] >= 2 and r['executed']['success']
            and r['executed']['tpg_hold_robot_s'] > 0]
    pick = min(cand, key=lambda h: runs['proposed'][h]['executed']['min_inter_cluster_distance_mm'])
    summ, trace = traced(tk[pick], runs['proposed'][pick], cache / f'fig4b_{pick[:16]}.json.gz')
    sb, g = scene_for(tk[pick]['task']); a0, a1 = plane(g)
    tt = np.array([f['t'] for f in trace]); pos = np.asarray([f['pos'] for f in trace])
    act = np.asarray([f['active'] for f in trace], bool); hold = np.asarray([f['hold'] for f in trace], bool)
    vel = np.linalg.norm(np.asarray([f['vel'] for f in trace]), axis=2)
    n = pos.shape[1]
    dmin, pair = pair_min(trace)
    k1 = int(np.nanargmin(dmin)); ci, cj = pair[k1]
    k0 = int(np.searchsorted(tt, tt[k1] - 8.0)); k2 = min(int(np.searchsorted(tt, tt[k1] + 8.0)), len(tt) - 1)
    ctr = .5 * (pos[k1, ci] + pos[k1, cj])
    KF = [(k0, 't$_0$ · 接近', 'Approach'), (k1, 't$_1$ · 避让', 'Avoid'), (k2, 't$_2$ · 通过', 'Recovery')]
    for q, (k, a, b) in enumerate(KF):
        x = 7.5 + q * 55.1
        rect(bg, x, 70.1, 52.3, 22.4, fc='white', ec=INK3, lw=.5)
        txt(bg, x + 1.0, 71.3, a, size=4.8)
        txt(bg, x + 1.0, 89.6, b, size=4.4, color=INK2, va='center')
        ax = dax(fig, x + 14.0, 70.8, 37.6, 21.2)
        draw_tree(ax, g, a0, a1, lw=3.2)
        for c in range(n):
            lo_ = max(0, k - 24)
            m = act[lo_:k + 1, c]
            if m.any():
                ax.plot(pos[lo_:k + 1, c, a0][m], pos[lo_:k + 1, c, a1][m], color=CL[c % 4], lw=.7, alpha=.7,
                        zorder=5)
            if act[k, c]:
                ax.add_patch(plt.Circle((pos[k, c, a0], pos[k, c, a1]), 1.0, fc='none', ec=CL[c % 4], lw=.4,
                                        ls=(0, (1.6, 1.0)), zorder=6))
                ax.plot(pos[k, c, a0], pos[k, c, a1], 'o', ms=3.2, mfc=CL[c % 4],
                        mec='#000' if hold[k, c] else 'white', mew=.6, zorder=7)
        R = 6.0
        ax.set_xlim(ctr[a0] - R * 1.75, ctr[a0] + R * 1.75); ax.set_ylim(ctr[a1] - R, ctr[a1] + R)
        ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')
        txt(bg, x + 1.0, 76.0, f't = {tt[k]:.1f} s\nd$_{{min}}$ = {dmin[k]:.2f} mm', size=4.2, color=INK2,
            linespacing=1.4)
    rect(bg, 7.5, 94.3, 164.8, 21.8, fc='white', ec=INK3, lw=.5)
    axs = dax(fig, 20.0, 96.2, 148.0, 7.6, frame=True)
    axs.plot(tt, dmin, color=INK, lw=.7, zorder=4)
    axs.axhline(2.0, color='#d64545', lw=.6, ls=(0, (3, 1.6)), zorder=3)
    axs.text(tt[-1], 2.15, 'd$_{safe}$ = 2 mm', fontsize=3.8, ha='right', va='bottom', color='#d64545')
    axs.set_ylim(0, max(8, np.nanpercentile(dmin, 95))); axs.set_xticklabels([])
    spine(axs, 'clearance\n(mm)', size=4.0)
    axv = dax(fig, 20.0, 104.8, 148.0, 7.6, frame=True)
    for c in range(n):
        m = act[:, c]
        axv.plot(tt[m], vel[m, c], color=CL[c % 4], lw=.6, zorder=4)
        hm = m & hold[:, c]
        if hm.any():
            axv.plot(tt[hm], np.full(hm.sum(), -.004 - .006 * c), '|', ms=1.6, mew=.5, color=CL[c % 4], zorder=4)
    spine(axv, 'speed\n(mm/s)', size=4.0)
    for ax_ in (axs, axv):
        ax_.set_xlim(tt[0], tt[-1])
        for q, (k, *_r) in enumerate(KF):
            ax_.axvline(tt[k], color=INK3, lw=.5, ls=(0, (1.4, 1.0)), zorder=2)
    for q, (k, *_r) in enumerate(KF):
        xx = 20.0 + 148.0 * (tt[k] - tt[0]) / (tt[-1] - tt[0])
        txt(bg, xx, 95.2, ['t$_0$', 't$_1$', 't$_2$'][q], size=4.4, ha='center', va='center')
    txt(bg, 28.0, 117.9, f"Speed / clearance（实测曲线，横轴 s）· {tk[pick]['task']['anatomy']} · N = {n} · "
        f"{tk[pick]['task']['flow_mode']} · 黑边 = 该集群处于通行等待 · 速度轴下方竖线 = 等待时段",
        size=4.0, color=INK2, va='center')
    sb.probe.close()
    write_csv(out, 'fig4b_trace', ['t_s', 'min_pair_mm'] + [f'speed_c{c}' for c in range(n)]
              + [f'hold_c{c}' for c in range(n)],
              [[f'{tt[k]:.2f}', f'{dmin[k]:.4f}'] + [f'{vel[k, c]:.5f}' for c in range(n)]
               + [int(hold[k, c]) for c in range(n)] for k in range(len(tt))])

    METH = [('fixedN_root', 'Fixed N=3 · root', BASE), ('fixedN_opt', 'Fixed N=3 · opt. release', CL[0]),
            ('adaptiveN_root', 'Graph N · root', CL[3]), ('proposed', 'Proposed (joint)', CL[2])]
    FL = [('weak', 'weak\n0.025'), ('strong', 'strong\n0.10'), ('pulsatile', 'pulsatile\n0.05')]
    rows4c = []
    for letter, title, px, pw, key, ylab, sc in [
            ('c', '血流 / 障碍条件下的鲁棒性', 3.6, 84.3, 'safe_success', 'Safe success (%)', 100.),
            ('d', '安全代价与失败统计', 90.3, 86.1, 'contact', 'Wall + obstacle contact\n(robot·s)', 1.)]:
        panel(bg, letter, title, px, 123.1, pw, 35.8, rule_w=pw - 10)
        ax = dax(fig, px + 12.5, 132.0, pw - 15.5, 18.2, frame=True)
        w = .19
        for mi, (arm, lab, col) in enumerate(METH):
            for fi, (fm, _) in enumerate(FL):
                ex = [r['executed'] for h, r in runs[arm].items() if tk[h]['task']['flow_mode'] == fm]
                v = [e['safe_success'] if key == 'safe_success' else
                     e['wall_contact_robot_s'] + e['obstacle_contact_robot_s'] for e in ex]
                m, lo, hi = boot_ci(v, seed=fi * 10 + mi)
                xx = fi + (mi - 1.5) * w
                ax.bar(xx, m * sc, width=w * .92, color=col, zorder=4)
                ax.plot([xx, xx], [lo * sc, hi * sc], color=INK, lw=.5, zorder=5)
                if key == 'contact':
                    coll = np.mean([bool(e['obstacle_collision']) for e in ex])
                    fail = np.mean([not e['success'] for e in ex])
                    rows4c.append([arm, fm, len(ex), 'contact', m, lo, hi, coll, fail])
                else:
                    rows4c.append([arm, fm, len(ex), 'safe_success', m, lo, hi, '', ''])
        ax.set_xticks(range(3)); ax.set_xticklabels([f[1] for f in FL], fontsize=4.1)
        if key == 'safe_success':
            ax.set_ylim(0, 100)
        spine(ax, ylab, size=4.1)
        txt(bg, px + pw / 2 + 4, 155.6, 'Flow conditions（入口流速 mm/s；障碍固定 8 颗粒，未分档）', size=3.8,
            color=INK2, ha='center', va='center')
    for mi, (arm, lab, col) in enumerate(METH):
        xx = 8.0 + mi * 20.0
        rect(bg, xx, 129.0, 2.4, 1.8, fc=col, ec='none', r=.2, z=5)
        txt(bg, xx + 3.0, 129.9, lab, size=3.7, color=INK2, va='center')
    fail_txt = []
    for arm, lab, _c in METH:
        ex = [r['executed'] for r in runs[arm].values()]
        fail_txt.append(f"{lab.split(' ·')[0] if arm != 'proposed' else 'Proposed'}: 失败 "
                        f"{np.mean([not e['success'] for e in ex]) * 100:.0f}% · 碰撞 "
                        f"{np.mean([bool(e['obstacle_collision']) for e in ex]) * 100:.1f}%")
    txt(bg, 101.5, 129.9, '  |  '.join(f.replace('Fixed N=3', 'FixN') for f in fail_txt[::3]), size=3.6,
        color=INK2, va='center')
    write_csv(out, 'fig4cd_flow', ['arm', 'flow_mode', 'n', 'metric', 'mean', 'ci_lo', 'ci_hi',
                                       'obstacle_collision_rate', 'failure_rate'], rows4c)
    save(fig, out, 'fig4', """
Fig. 4 | 血流扰动与动态避碰仿真 (frame: VRL_NMI_图片布置.pptx slide 4).
a, One carotid-bifurcation scene executed under the three registered flow regimes (inlet 0.025 mm/s
steady, 0.10 mm/s steady, 0.05 mm/s pulsatile). Geometry, targets and obstacle particles are identical
across the three (the scene generator draws them before the flow), and the global layer re-plans for
each. The frozen test set has no such paired triplets -- each base task carries one flow regime -- so
this panel is an illustrative replay and is not pooled with c or d.
b, Keyframes of a close approach in one frozen-test episode (proposed configuration, rule-based local
controller), chosen as the successful N >= 2 episode with passage holds and the smallest inter-cluster
distance. t1 is the closest approach; t0 and t2 are 8 s before and after. Dashed circles have radius
1 mm, so two touching circles mean d = d_safe = 2 mm; a black outline marks a cluster that is holding
at a passage gate. Below, the measured minimum pairwise distance and per-cluster speed on the same time
axis, with hold intervals as ticks.
c, d, Contact-free success and wall + obstacle contact by flow regime for four global-layer arms on the
frozen test set (40 tasks per regime per arm; bars are means, whiskers 95% task-level bootstrap
intervals). Obstacle load was fixed at 8 particles per scene, so the pptx "obstacle conditions" axis
has a single level. All arms share the same rule-based local controller.
""")


FIGS['fig4'] = fig4


def fig5(out):
    """pptx slide 5: 集群规模与时空协同仿真."""
    runs = load_runs(CFG / 'test_runs.jsonl')
    tk = {t['base_task_hash']: t for t in tasks('test')}
    fig, bg = page()
    head(bg, 5, '集群规模与时空协同仿真')
    cache = out / '_cache'

    panel(bg, 'a', 'N=1、2、3 的任务轨迹（同场景、同目标和预算）', 3.6, 14.2, 172.8, 42.0, rule_w=168.8)
    base = sorted(h for h, r in runs['proposed'].items() if tk[h]['task']['anatomy'] == 'coronary_lm_bifurcation'
                  and tk[h]['task']['n_targets'] >= 4 and r['configuration']['n'] >= 2)[0]
    bt = dict(tk[base]['task'])
    rows5a = []
    for i, k in enumerate((1, 2, 3)):
        x = 7.6 + i * 55.1
        rect(bg, x, 24.8, 52.5, 25.2, fc='white', ec=INK3, lw=.5)
        summ, trace, cfg = replay(bt, cache / f'fig5a_{base[:12]}_N{k}.json.gz', n_fixed=k)
        sb, g = scene_for(bt); a0, a1 = plane(g)
        ax = dax(fig, x + .8, 25.4, 31.0, 19.4)
        draw_run(ax, g, sb, trace, cfg, a0, a1)
        sb.probe.close()
        nt = len(sb.targets)
        verdict = '安全成功' if summ['safe_success'] else ('成功（有接触）' if summ['success'] else '失败')
        info = (f"目标 {int(round(summ['target_coverage'] * nt))}/{nt}\nT_last {summ['T_last_deadline_scored_s']:.0f} s\n"
                f"接触 {summ['wall_contact_robot_s']:.1f} robot·s\n间距违规 {summ['spacing_violation_pair_s']:.1f} pair·s\n"
                f"等待 {summ['tpg_hold_robot_s']:.0f} robot·s\n{verdict}")
        txt(bg, x + 33.2, 26.4, info, size=3.9, color=INK2, linespacing=1.3)
        txt(bg, x + 1.0, 47.0, f'N = {k}', size=5.2, weight='bold', va='center')
        rows5a.append([k, summ['success'], summ['safe_success'], summ['target_coverage'],
                       summ['T_last_deadline_scored_s'], summ['wall_contact_robot_s'], summ['spacing_violation_pair_s'],
                       summ['tpg_hold_robot_s']])
    chosen = runs['proposed'][base]['configuration']['n']
    tag(bg, 7.6, 51.6, f"同一场景、同一截止时间，N 固定为 1/2/3 后由全局层规划；全局层自选 N = {chosen}。示意重放，不计入 c、d",
        size=3.6)
    write_csv(out, 'fig5a_n_replay', ['n_fixed', 'success', 'safe_success', 'target_coverage', 'T_last_s',
                                          'wall_contact', 'violation_pair_s', 'hold_robot_s'], rows5a)

    panel(bg, 'b', 'TPG 通行权限与安全层改写的对齐时序', 3.6, 58.9, 172.8, 59.5, rule_w=168.8)
    cand = [h for h, r in runs['proposed'].items() if r['configuration']['n'] >= 2 and r['executed']['success']
            and r['executed']['tpg_hold_robot_s'] > 0]
    pick = min(cand, key=lambda h: runs['proposed'][h]['executed']['min_inter_cluster_distance_mm'])
    summ, trace = traced(tk[pick], runs['proposed'][pick], cache / f'fig4b_{pick[:16]}.json.gz')
    tt = np.array([f['t'] for f in trace]); act = np.asarray([f['active'] for f in trace], bool)
    hold = np.asarray([f['hold'] for f in trace], bool); shield = np.asarray([f['shield'] for f in trace], bool)
    wrw = np.asarray([f['wall_rw'] for f in trace], bool)
    parked = np.asarray([f['parked'] for f in trace], bool)[:, :act.shape[1]]
    n = act.shape[1]
    rect(bg, 7.6, 68.7, 113.0, 43.8, fc='white', ec=INK3, lw=.5)
    txt(bg, 9.0, 70.4, '实测时序：等待（浅灰）/ 通行（蓝）/ 安全改写：间距护盾（橙）、壁面投影（深灰细条）',
        size=4.6, color=INK)
    axg = dax(fig, 22.0, 76.0, 96.0, 30.0)
    dt = float(np.median(np.diff(tt)))
    def spans(mask):
        out_, k = [], 0
        while k < len(mask):
            if mask[k]:
                j = k
                while j + 1 < len(mask) and mask[j + 1]:
                    j += 1
                out_.append((tt[k], tt[j] - tt[k] + dt)); k = j + 1
            else:
                k += 1
        return out_
    stats = []
    for c in range(n):
        y = n - 1 - c
        wait = (hold[:, c] & act[:, c]) | (parked[:, c] & ~act[:, c])
        go = act[:, c] & ~hold[:, c]
        sh = act[:, c] & shield[:, c]
        wp = act[:, c] & wrw[:, c]
        axg.broken_barh(spans(wait), (y - .32, .64), fc='#d5d9df', ec='none', zorder=3)
        axg.broken_barh(spans(go), (y - .32, .64), fc=CL[0], ec='none', zorder=3)
        axg.broken_barh(spans(wp), (y - .40, .08), fc=INK, ec='none', zorder=4)
        axg.broken_barh(spans(sh), (y - .16, .32), fc='#eb6834', ec='none', zorder=5)
        stats.append([c + 1, float(wait.sum() * dt), float(go.sum() * dt), float(sh.sum() * dt), float(wp.sum() * dt)])
    axg.set_yticks(range(n)); axg.set_yticklabels([f'Cluster {c + 1}' for c in range(n)][::-1], fontsize=4.6)
    axg.set_xlim(tt[0], tt[-1]); axg.set_ylim(-.6, n - .4)
    dmin, pair = pair_min(trace)
    k1 = int(np.nanargmin(dmin))
    axg.axvline(tt[k1], color=INK, lw=.5, ls=(0, (1.6, 1.0)), zorder=5)
    axg.text(tt[k1], n - .45, f' 最近接近 t = {tt[k1]:.1f} s', fontsize=3.9, color=INK, va='bottom')
    spine(axg); axg.grid(False); axg.spines['left'].set_visible(False); axg.tick_params(axis='y', length=0)
    txt(bg, 118.0, 110.8, 'Time (s)  →', size=4.4, color=INK2, va='center', ha='right')
    txt(bg, 9.0, 110.8, f"{tk[pick]['task']['anatomy']} · {tk[pick]['task']['flow_mode']} · N = {n} · 与 Fig. 4b 同一 episode",
        size=3.8, color=INK2, va='center')

    rect(bg, 123.4, 69.2, 49.0, 43.8, fc='white', ec=INK3, lw=.5)
    txt(bg, 125.0, 70.8, '分叉冲突区局部快照', size=5.0, weight='bold')
    ev = np.flatnonzero((shield & act).any(1))
    kk = int(ev[np.argmin(np.abs(tt[ev] - tt[k1]))]) if len(ev) else k1
    sb, g = scene_for(tk[pick]['task']); a0, a1 = plane(g)
    pos = np.asarray([f['pos'] for f in trace]); cmd = np.asarray([f['cmd'] for f in trace])
    ax = dax(fig, 124.4, 75.0, 47.0, 28.6)
    draw_tree(ax, g, a0, a1, lw=5.0)
    for c in range(n):
        if act[kk, c]:
            p_ = pos[kk, c]
            ax.add_patch(plt.Circle((p_[a0], p_[a1]), 1.0, fc='none', ec=CL[c % 4], lw=.45, ls=(0, (1.6, 1.0)), zorder=6))
            ax.plot(p_[a0], p_[a1], 'o', ms=3.4, mfc=CL[c % 4], mec='#000' if hold[kk, c] else 'white', mew=.6, zorder=7)
            v = cmd[kk, c]
            sc = 4.0 / max(np.linalg.norm(cmd[kk][act[kk]], axis=1).max(), 1e-9)
            ax.annotate('', xy=(p_[a0] + sc * v[a0], p_[a1] + sc * v[a1]), xytext=(p_[a0], p_[a1]),
                        arrowprops=dict(arrowstyle='-|>', color='#eb6834' if shield[kk, c] else INK,
                                        lw=.6, shrinkA=0, shrinkB=0), zorder=8)
    ctr = pos[kk][act[kk]].mean(0)
    ax.set_xlim(ctr[a0] - 8, ctr[a0] + 8); ax.set_ylim(ctr[a1] - 6, ctr[a1] + 6)
    ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')
    sb.probe.close()
    txt(bg, 125.5, 104.6, f't = {tt[kk]:.1f} s · 箭头 = 执行指令 u_exec\n橙色 = 该集群本步被间距护盾改写\n'
        '（trace 未记录改写前的 u$_t$，只能画 u_exec）', size=3.8, color=INK2, linespacing=1.3)
    write_csv(out, 'fig5b_timeline', ['cluster', 'wait_s', 'pass_s', 'shield_rewrite_s', 'wall_projection_s'], stats)

    panel(bg, 'c', '协同收益与安全代价', 3.6, 120.9, 83.9, 38.0, rule_w=73.9)
    byn = defaultdict(list)
    for h, r in runs['proposed'].items():
        byn[r['configuration']['n']].append(r['executed'])
    Ns = sorted(byn)
    ax = dax(fig, 15.0, 129.6, 62.0, 17.0, frame=True)
    cov = [boot_ci([e['target_coverage'] for e in byn[k]], seed=k) for k in Ns]
    tl = [boot_ci([e['T_last_deadline_scored_s'] for e in byn[k]], seed=k + 9) for k in Ns]
    vi = [boot_ci([e['spacing_violation_pair_s'] for e in byn[k]], seed=k + 19) for k in Ns]
    ax.errorbar(Ns, [c[0] * 100 for c in cov], yerr=[[100 * (c[0] - c[1]) for c in cov], [100 * (c[2] - c[0]) for c in cov]],
                color=CL[0], marker='o', ms=2.6, lw=.8, elinewidth=.5, capsize=1.2, zorder=5, label='任务覆盖率 (%)')
    ax.set_ylim(0, 105); ax.set_xticks(Ns); ax.set_xticklabels([f'{k}\n(n={len(byn[k])})' for k in Ns], fontsize=4.0)
    spine(ax, '任务覆盖率 (%)', size=4.0)
    ax2 = ax.twinx(); ax2.patch.set_alpha(0)
    ax2.errorbar(Ns, [c[0] for c in tl], yerr=[[c[0] - c[1] for c in tl], [c[2] - c[0] for c in tl]], color=CL[1],
                 marker='s', ms=2.4, lw=.8, elinewidth=.5, capsize=1.2, zorder=5)
    ax2.set_ylim(0, 320); ax2.tick_params(labelsize=4.2, length=1.6, width=.4, pad=1.2, colors=CL[1])
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.set_ylabel('完成时间 T_last (s)', fontsize=4.0, color=CL[1], labelpad=1.5)
    txt(bg, 7.0, 152.0, '间距违规 pair·s：' + '  '.join(f'N={k} {v[0]:.2f}' for k, v in zip(Ns, vi)), size=3.9,
        color=INK2)
    txt(bg, 7.0, 155.0, 'Number of clusters N（全局层所选，按 N 分组；任务难度随 N 变化，非配对比较）', size=3.8, color=INK2)
    write_csv(out, 'fig5c_by_n', ['n', 'tasks', 'coverage', 'coverage_lo', 'coverage_hi', 'T_last', 'T_lo', 'T_hi',
                                      'violation_pair_s'],
              [[k, len(byn[k]), *cov[i], *tl[i], vi[i][0]] for i, k in enumerate(Ns)])

    panel(bg, 'd', 'TPG 与间距护盾消融', 90.0, 120.9, 86.4, 38.0, rule_w=76.4)
    ARMS = [('proposed', 'Full', CL[2]), ('abl_no_tpg', 'w/o TPG', CL[1]), (None, 'w/o shield', None)]
    ax = dax(fig, 103.0, 129.6, 40.0, 17.0, frame=True)
    rows5d = []
    for i, (arm, lab, col) in enumerate(ARMS):
        if arm is None:
            ax.bar(i, 100, width=.6, fc='none', ec=INK3, lw=.5, ls=(0, (2.2, 1.4)), zorder=3)
            ax.text(i, 50, '未运行', ha='center', va='center', fontsize=4.0, color='#b4791a', fontweight='bold')
            continue
        ex = list(runs[arm].values())
        m, lo, hi = boot_ci([r['executed']['safe_success'] for r in ex], seed=i)
        ax.bar(i, m * 100, width=.6, color=col, zorder=4)
        ax.plot([i, i], [lo * 100, hi * 100], color=INK, lw=.5, zorder=5)
        ax.text(i, hi * 100 + 2, f'{m * 100:.1f}', ha='center', fontsize=4.0, color=INK)
        e = [r['executed'] for r in ex]
        rows5d.append([arm, len(e), m, lo, hi, np.mean([x['success'] for x in e]), np.mean([x['conflict'] for x in e]),
                       np.mean([x['spacing_violation_pair_s'] for x in e]), np.mean([x['T_last_deadline_scored_s'] for x in e])])
    ax.set_xticks(range(3)); ax.set_xticklabels([a[1] for a in ARMS], fontsize=4.2); ax.set_ylim(0, 100)
    spine(ax, 'Safe success (%)', size=4.0)
    V = json.loads((CFG / 'test_summary.json').read_text())['paired_vs_proposed']
    lines = []
    for r in rows5d:
        lines.append(f"{'Full' if r[0] == 'proposed' else 'w/o TPG'}：成功 {r[5] * 100:.1f}%\n  冲突任务 {r[6] * 100:.1f}%"
                     f" · 违规 {r[7]:.2f}\n  T_last {r[8]:.0f} s")
    txt(bg, 145.5, 129.4, '\n'.join(lines), size=3.7, color=INK2, linespacing=1.35)
    txt(bg, 145.5, 141.6, '执行期 TPG 在全局层配置上\n没有可测效应（Phase B）；\nw/o shield 是安全层消融，\n'
        '注册计划中未运行', size=3.7, color=INK2, linespacing=1.35)
    txt(bg, 105.5, 150.0, 'Matched variants：同 120 个冻结测试任务、同全局层配置', size=3.9, color=INK2)
    write_csv(out, 'fig5d_ablation', ['arm', 'n', 'safe_success', 'lo', 'hi', 'success', 'conflict',
                                          'violation_pair_s', 'T_last_s'], rows5d)
    save(fig, out, 'fig5', """
Fig. 5 | 集群规模与时空协同仿真 (frame: VRL_NMI_图片布置.pptx slide 5).
a, One coronary-bifurcation scene with N pinned to 1, 2 and 3 and everything else held fixed (geometry,
targets, obstacles, deadline, executor); the global layer plans each. Illustrative replay, not part of
the frozen test statistics.
b, Measured passage timeline of the Fig. 4b episode: grey = waiting (parked before release, or held at a
passage gate), blue = moving, orange = a step whose command the safety layer rewrote (spacing shield or
wall projection). The snapshot on the right is the rewrite step nearest the closest approach; arrows are
the executed command. The trace stores only the executed command, so the pre-rewrite command u_t that
the pptx frame asks for cannot be drawn.
c, Executed coverage and last-arrival time of the proposed hierarchy grouped by the N the global layer
chose (test set, n per group shown; 95% bootstrap intervals). This is observational: the planner picks
larger N for harder tasks, so the groups differ in task as well as in N. A fixed-N sweep on paired
tasks was not registered.
d, Execution-time ablations on the same 120 test tasks and the same planned configurations. Removing the
passage-order coordination (TPG) changes no metric measurably, because the global layer's
configurations leave nothing to coordinate (Phase B, Phase C). The shield ablation was never run.
""")


FIGS['fig5'] = fig5


def fig6(out):
    """pptx slide 6: 体外平台与导航验证. No in vitro data exists; the frame is kept with its placeholders."""
    fig = plt.figure(figsize=(PAGE_W * MM, 214.0 * MM))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, PAGE_W); bg.set_ylim(214.0, 0); bg.axis('off')
    head(bg, 6, '体外平台与导航验证')
    rect(bg, 3.6, 13.0, 172.8, 0.0, ec='none')
    BOX = [('a', '磁驱动体外平台与可控血管通道', 3.6, 14.2, 172.8, 44.5,
            [(7.3, 24.3, 104.5, 28.9, '完整平台实拍（待采集）'), (114.7, 24.3, 57.9, 28.9, '透明通道与成像视野\n管径 / 比例尺 / 流向待标注')]),
           ('b', '真实血流中的连续导航与避碰', 3.6, 61.0, 172.8, 44.5,
            [(7.1 + i * 55.4, 71.1, 52.7, 28.4, f'{s}\n显微实拍待替换 · Scale bar') for i, s in
             enumerate(('t₀ · 起点', 't₁ · 分叉避碰', 't₂ · 目标到达'))]),
           ('c', 'N=1/2/3 多集群体外协同', 3.6, 108.0, 106.8, 50.8,
            [(7.1 + i * 33.2, 118.5, 31.0, 34.8, f'N = {k}\n体外图待采集') for i, k in enumerate((1, 2, 3))]),
           ('d', 'Sim-to-real  定量对照', 114.9, 107.9, 63.3 - 1.8, 50.8,
            [(118.5, 118.5, 55.0, 34.8, 'Safe success：Simulation / in vitro\n重复实验数据待填，并报告 n 与区间')]),
           ('e', '不同流场下的单集群导航', 3.6, 160.2, 106.8, 50.8,
            [(7.1 + i * 33.2, 170.7, 31.0, 34.8, f'{s}\n显微图待替换') for i, s in enumerate(('弱稳态流', '强稳态流', '脉动流'))])]
    for letter, title, x, y, w, h, slots in BOX:
        panel(bg, letter, title, x, y, w, h, rule_w=w - 4)
        for sx, sy, sw, sh, s in slots:
            nodata(bg, sx, sy, sw, sh, s, 'Phase I 未运行 · 无数据')
    rect(bg, 114.9, 160.2, 61.5, 50.8, fc='#fff7e6', ec='#b4791a', lw=.6)
    txt(bg, 117.0, 163.0, '证据状态', size=5.6, weight='bold', color='#7a5212')
    txt(bg, 117.0, 169.0, '本图没有任何实测数据。\n\n· 磁驱动平台：无实验，只有协议\n  （MAGNETIC_VALIDATION/PROTOCOL.md）\n'
        '· d_safe = 2 mm 能否避免磁团间干涉、\n  磁团能否被原地保持：均为假设\n· 递药只用到达作为代理\n\n'
        '面板 e 对应 ppt 第 6 页底部第二个 “c”\n（原稿字母重复），此处顺延为 e。',
        size=4.2, color=INK, linespacing=1.4)
    save(fig, out, 'fig6', """
Fig. 6 | 体外平台与导航验证 (frame: VRL_NMI_图片布置.pptx slide 6).
The pptx frame is reproduced with every slot left as its placeholder. No physical magnetic experiment
has been run (Phase I: protocol only, research/NMI_V3/MAGNETIC_VALIDATION/PROTOCOL.md), so no panel in
this figure contains data. The frame's second panel "c" (single-cluster navigation under three flow
regimes) is relabelled e; the slide itself extends below its page boundary and the figure follows the
slide content, not the page size.
""")


FIGS['fig6'] = fig6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [x for x in a.only.split(',') if x] or sorted(FIGS)
    for name in want:
        print(f'{name} ...', flush=True)
        FIGS[name](a.out)
    print('done ->', a.out)


if __name__ == '__main__':
    main()
