"""Evaluate BC/DAgger checkpoints and summarize 3-seed multi-scale CNN pure continuous PPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.v3 import summarize_imitation_direct_ppo as prev_sum
from scripts.v3 import visual_direct_ppo as vdp


rp, previous, old, study = vdp.rp, vdp.previous, vdp.old, vdp.study
SEEDS = (61251, 61252, 61253)


def eval_stage_model(pool, out_dir, weights, test_cases, fresh_cases, archive, baseline, original):
    out_dir.mkdir(parents=True, exist_ok=True)
    test_file = out_dir / 'test_routes.json'
    if not test_file.exists():
        test_groups = vdp.evaluate(pool, test_cases, out_dir, 61250, weights, 'test')
    else:
        raw = rp.exp.load(test_file)
        test_groups = {c: rp.prior.old.checked(raw[str(c)], test_cases) for c in previous.COUNTS}
    if not (out_dir / 'test_summary.json').exists():
        controls = old.archived_controls(archive, baseline, test_cases, test_cases)
        orig = study.archived_ppo(original, test_cases)
        study.report(out_dir, 'test', controls, orig, test_groups)

    fresh_file = out_dir / 'fresh_routes.json'
    if not fresh_file.exists():
        fresh_groups = vdp.evaluate(pool, fresh_cases, out_dir, 61250, weights, 'fresh')
    else:
        raw = rp.exp.load(fresh_file)
        fresh_groups = {c: rp.prior.old.checked(raw[str(c)], fresh_cases) for c in previous.COUNTS}
    if not (out_dir / 'fresh_summary.json').exists():
        rp.exp.save(
            out_dir / 'fresh_summary.json',
            {c: previous.summary(rows, rows) for c, rows in fresh_groups.items()},
        )
    return test_groups, fresh_groups


def load_ray24_best(ray24_dir, test_cases, fresh_cases):
    """Load seed_61252 (best validation among prior 24-ray 3-seed PPO) for paired comparison."""
    folder = ray24_dir / 'seed_61252'
    t_raw = rp.exp.load(folder / 'test_routes.json')
    f_raw = rp.exp.load(folder / 'fresh_routes.json')
    return (
        {c: rp.prior.old.checked(t_raw[str(c)], test_cases) for c in previous.COUNTS},
        {c: rp.prior.old.checked(f_raw[str(c)], fresh_cases) for c in previous.COUNTS},
    )


def fmt_rate(safe, n):
    return f'{safe}/{n} ({100.0 * safe / n:.2f}%)'


def fmt_pp(stat):
    lo, hi = stat['ci95_pp']
    return f"{stat['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] ({stat['rescues']}/{stat['losses']}, p={stat['mcnemar_p']:.3g})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--ray24-dir', type=Path, required=True)
    parser.add_argument('--teacher-dir', type=Path, required=True)
    parser.add_argument('--dense-dir', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()

    root = args.root.resolve()
    rp.cam.single_thread()
    panel = rp.exp.load(previous.PANEL)
    fresh_cases = rp.exp.load(args.teacher_dir / 'fresh_routes.json')
    vdp.base_direct.audit(panel, fresh_cases)
    test_cases = panel['test']

    distill_meta = rp.exp.load(root / 'distill_selection.json')
    init_weights = root / 'student_init.pt'
    if rp.cam.digest(init_weights) != distill_meta['student_init_sha256']:
        raise ValueError('student_init.pt sha256 mismatch')

    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        bc_test, bc_fresh = eval_stage_model(
            pool, root / 'bc_eval', root / 'student_bc.pt',
            test_cases, fresh_cases, args.archive, args.baseline, args.original,
        )
        dag_test, dag_fresh = eval_stage_model(
            pool, root / 'dagger_eval', init_weights,
            test_cases, fresh_cases, args.archive, args.baseline, args.original,
        )

    test_ctrls = prev_sum.load_test_controls(
        args.archive, args.baseline, args.original, args.teacher_dir, args.dense_dir, test_cases
    )
    fresh_ctrls = prev_sum.load_fresh_controls(args.teacher_dir, args.dense_dir, fresh_cases)
    ray24_test, ray24_fresh = load_ray24_best(args.ray24_dir, test_cases, fresh_cases)
    for c in previous.COUNTS:
        test_ctrls[c]['ray24_ppo'] = ray24_test[c]
        fresh_ctrls[c]['ray24_ppo'] = ray24_fresh[c]

    bc_paired = {
        'test': {str(c): prev_sum.paired_against_arms(bc_test[c], test_ctrls[c]) for c in previous.COUNTS},
        'fresh': {str(c): prev_sum.paired_against_arms(bc_fresh[c], fresh_ctrls[c]) for c in previous.COUNTS},
    }
    rp.exp.save(root / 'bc_eval' / 'paired_comparisons.json', bc_paired)
    for c in previous.COUNTS:
        test_ctrls[c]['cnn_bc'] = bc_test[c]
        fresh_ctrls[c]['cnn_bc'] = bc_fresh[c]

    dag_paired = {
        'test': {str(c): prev_sum.paired_against_arms(dag_test[c], test_ctrls[c]) for c in previous.COUNTS},
        'fresh': {str(c): prev_sum.paired_against_arms(dag_fresh[c], fresh_ctrls[c]) for c in previous.COUNTS},
    }
    rp.exp.save(root / 'dagger_eval' / 'paired_comparisons.json', dag_paired)
    for c in previous.COUNTS:
        test_ctrls[c]['cnn_dagger'] = dag_test[c]
        fresh_ctrls[c]['cnn_dagger'] = dag_fresh[c]

    seed_records = {}
    for seed in SEEDS:
        folder = root / f'seed_{seed}'
        comp = rp.exp.load(folder / 'complete.json')
        tested = comp['tested']
        if rp.cam.digest(folder / tested['file']) != tested['sha256']:
            raise ValueError(f'Checkpoint sha256 mismatch in {folder}')
        t_raw = rp.exp.load(folder / 'test_routes.json')
        f_raw = rp.exp.load(folder / 'fresh_routes.json')
        s_test = {c: rp.prior.old.checked(t_raw[str(c)], test_cases) for c in previous.COUNTS}
        s_fresh = {c: rp.prior.old.checked(f_raw[str(c)], fresh_cases) for c in previous.COUNTS}
        t_comp = {str(c): prev_sum.paired_against_arms(s_test[c], test_ctrls[c]) for c in previous.COUNTS}
        f_comp = {str(c): prev_sum.paired_against_arms(s_fresh[c], fresh_ctrls[c]) for c in previous.COUNTS}
        rp.exp.save(folder / 'test_paired_all.json', t_comp)
        rp.exp.save(folder / 'fresh_paired_summary.json', f_comp)
        seed_records[str(seed)] = dict(complete=comp, test=t_comp, fresh=f_comp)

    agg = {}
    for split_name, n_routes in (('test', 768), ('fresh', 160)):
        agg[split_name] = {}
        for c_str in ('28', '48'):
            safes = [seed_records[str(s)][split_name][c_str]['vs_base']['safe'] for s in SEEDS]
            pcts = [100.0 * v / n_routes for v in safes]
            walls = [seed_records[str(s)][split_name][c_str]['vs_base']['collision_types']['wall_only'] for s in SEEDS]
            parts = [seed_records[str(s)][split_name][c_str]['vs_base']['collision_types']['particle_only'] for s in SEEDS]
            agg[split_name][c_str] = dict(
                safe_per_seed=safes,
                mean_safe=float(np.mean(safes)),
                std_safe=float(np.std(safes, ddof=1)),
                mean_pct=float(np.mean(pcts)),
                std_pct=float(np.std(pcts, ddof=1)),
                mean_wall_only=float(np.mean(walls)),
                mean_particle_only=float(np.mean(parts)),
            )

    ray24_sum = rp.exp.load(args.ray24_dir / 'summary.json')['aggregate']
    payload = dict(
        distill=distill_meta,
        bc=bc_paired,
        dagger=dag_paired,
        seeds=seed_records,
        aggregate=agg,
        ray24_aggregate=ray24_sum,
    )
    rp.exp.save(root / 'summary.json', payload)

    lines = [
        '# 双目多尺度 CNN + 纯连续三维位移 PPO（三种子）实验验收报告',
        '',
        '## 1. 方法改进与严格边界',
        '',
        '- **纯连续无引导推理**：推理阶段策略直接输出三维连续位移 $(\\Delta x, \\Delta y, \\Delta z)$（球内映射上限 $1.10\\text{ mm}$），**不使用**任何外部引导向量（guide）、参考位移、QR-DQN/规则基线输出或候选动作选择器。',
        '- **双平面多尺度视觉与粒子集合编码**：恢复双目管腔分割图像输入（3 帧历史全局 $27\\times 27$ 视野 + 当前帧局部高分辨率 $27\\times 27$ 中央凹裁剪，共 8 通道）+ 8 主轴射线 + 26 方向三维立体连通走廊射线 + PointNet 置换不变动态粒子编码（含相对偏移、速度、0.5 s 线性外推与接近率）+ 指令对齐血流漂移估计。',
        '- **安全轨迹蒸馏 + 交互式 DAgger + 16 重精确几何对称增强**：仅从 `train` 集采集安全到靶轨迹（63,335 步 BC + 36,707 步交互式 DAgger），剔除碰撞演示污染，并在三维反射与 YZ 视角互换共 16 重精确对称群下训练。',
        '- **解耦 Critic 预热 + 锚点信任域 PPO**：Actor 与 Critic 完全解耦；先在 320 条在策轨迹（20,614 步）上预训练 Critic，PPO 前 2 轮仅热身 Critic，随后以余弦退火学习率与 `student_init.pt` 位移锚点约束在三种子（61251、61252、61253）上各运行约 30 万步闭环决策，按 96 条验证路线（192 回合）选优冻结。',
        '',
        '## 2. 主指标总表（安全到靶率）',
        '',
        '| 策略类别 | 模型 / 组别 | 训练步数 | 验证 48 路线 (96) | 验证 96 路线 (192) | 原路线 28 障碍 (768) | 原路线 48 障碍 (768) | 新路线 28 障碍 (160) | 新路线 48 障碍 (160) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        f"| 纯连续从头训练 | `dense_safety` | 1,001,614 | 27/96 (28.12%) | — | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['dense_safety']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['dense_safety']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['dense_safety']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['dense_safety']), 160)} |",
        f"| 纯连续 24 射线 | 旧版 `student_bc` | 0 | 36/96 (37.50%) | — | 368/768 (47.92%) | 333/768 (43.36%) | 61/160 (38.12%) | 53/160 (33.12%) |",
        f"| 纯连续 24 射线 | 旧版三种子 PPO 均值 | ~300,000 | 39.0/96 (40.62%) | — | "
        f"{ray24_sum['test']['28']['mean_pct']:.2f}% ± {ray24_sum['test']['28']['std_pct']:.2f}% | "
        f"{ray24_sum['test']['48']['mean_pct']:.2f}% ± {ray24_sum['test']['48']['std_pct']:.2f}% | "
        f"{ray24_sum['fresh']['28']['mean_pct']:.2f}% ± {ray24_sum['fresh']['28']['std_pct']:.2f}% | "
        f"{ray24_sum['fresh']['48']['mean_pct']:.2f}% ± {ray24_sum['fresh']['48']['std_pct']:.2f}% |",
        f"| 纯连续单帧 CNN | `original_ppo` | ~40,000 | — | 97/192 (50.52%) | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['original_ppo']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['original_ppo']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['original_ppo']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['original_ppo']), 160)} |",
        f"| **纯连续多尺度 CNN** | **新版 `student_bc`** | 0 | {fmt_rate(distill_meta['bc_val48'][0], 96)} | {fmt_rate(distill_meta['bc_val96'][0], 192)} | "
        f"{fmt_rate(bc_paired['test']['28']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(bc_paired['test']['48']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(bc_paired['fresh']['28']['vs_base']['safe'], 160)} | "
        f"{fmt_rate(bc_paired['fresh']['48']['vs_base']['safe'], 160)} |",
        f"| **纯连续多尺度 CNN** | **新版 `student_dagger`** | 0 | {fmt_rate(distill_meta['dagger_val48'][0], 96)} | {fmt_rate(distill_meta['dagger_val96'][0], 192)} | "
        f"{fmt_rate(dag_paired['test']['28']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(dag_paired['test']['48']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(dag_paired['fresh']['28']['vs_base']['safe'], 160)} | "
        f"{fmt_rate(dag_paired['fresh']['48']['vs_base']['safe'], 160)} |",
    ]
    for s in SEEDS:
        rec = seed_records[str(s)]
        bv = rec['complete']['best_validation']
        step_n = rec['complete']['tested']['decisions']
        lines.append(
            f"| **纯连续多尺度 CNN** | **新版 PPO `seed_{s}`** | {step_n:,} | {fmt_rate(bv['score_48'][0], 96)} | {fmt_rate(bv['score'][0], 192)} | "
            f"{fmt_rate(rec['test']['28']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['test']['48']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['fresh']['28']['vs_base']['safe'], 160)} | "
            f"{fmt_rate(rec['fresh']['48']['vs_base']['safe'], 160)} |"
        )
    lines.extend([
        f"| **纯连续多尺度 CNN** | **新版三种子 PPO 均值 ± 标准差** | — | — | — | "
        f"**{agg['test']['28']['mean_pct']:.2f}% ± {agg['test']['28']['std_pct']:.2f}%** | "
        f"**{agg['test']['48']['mean_pct']:.2f}% ± {agg['test']['48']['std_pct']:.2f}%** | "
        f"**{agg['fresh']['28']['mean_pct']:.2f}% ± {agg['fresh']['28']['std_pct']:.2f}%** | "
        f"**{agg['fresh']['48']['mean_pct']:.2f}% ± {agg['fresh']['48']['std_pct']:.2f}%** |",
        f"| 含引导残差上界参考 | 教师 `history_safety_04` | — | 63/96 (65.62%) | 122/192 (63.54%) | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['teacher']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['teacher']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['teacher']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['teacher']), 160)} |",
        '',
        '## 3. 配对差异检验（百分点，95% 自助区间，救回/丢失，精确 McNemar p）',
        '',
        '| 组别 | 评测集与障碍 | 对旧版 24 射线最优 (`seed_61252`) | 对 `original_ppo` | 对起点 `student_dagger` | 对从头 `dense_safety` |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for s in SEEDS:
        rec = seed_records[str(s)]
        for split_label, key in (('768 原路线', 'test'), ('160 新路线', 'fresh')):
            for c_str in ('28', '48'):
                d = rec[key][c_str]
                lines.append(
                    f"| `seed_{s}` | {split_label} {c_str} | "
                    f"{fmt_pp(d['vs_ray24_ppo'])} | {fmt_pp(d['vs_original_ppo'])} | "
                    f"{fmt_pp(d['vs_cnn_dagger'])} | {fmt_pp(d['vs_dense_safety'])} |"
                )
    lines.extend([
        '',
        '## 4. 768 原路线碰撞类型消融诊断（仅碰壁 / 仅碰粒子）',
        '',
        f"- 旧版 24 射线三种子均值：28 障碍 `207.0 / 163.7`，48 障碍 `199.0 / 205.3`。",
        f"- 原单帧 CNN `original_ppo`：28 障碍 `163 / 163`，48 障碍 `180 / 216`。",
        f"- 新版多尺度 CNN `student_bc`：28 障碍 `{bc_paired['test']['28']['vs_base']['collision_types']['wall_only']} / {bc_paired['test']['28']['vs_base']['collision_types']['particle_only']}`，"
        f"48 障碍 `{bc_paired['test']['48']['vs_base']['collision_types']['wall_only']} / {bc_paired['test']['48']['vs_base']['collision_types']['particle_only']}`。",
        f"- 新版多尺度 CNN `student_dagger`：28 障碍 `{dag_paired['test']['28']['vs_base']['collision_types']['wall_only']} / {dag_paired['test']['28']['vs_base']['collision_types']['particle_only']}`，"
        f"48 障碍 `{dag_paired['test']['48']['vs_base']['collision_types']['wall_only']} / {dag_paired['test']['48']['vs_base']['collision_types']['particle_only']}`。",
        f"- 新版多尺度 CNN 三种子 PPO 均值：28 障碍 `{agg['test']['28']['mean_wall_only']:.1f} / {agg['test']['28']['mean_particle_only']:.1f}`，"
        f"48 障碍 `{agg['test']['48']['mean_wall_only']:.1f} / {agg['test']['48']['mean_particle_only']:.1f}`。",
        '',
        '[蒸馏选型记录](distill_selection.json) · [BC 评测](bc_eval) · [DAgger 评测](dagger_eval) · [完整统计汇总](summary.json)',
        '',
    ])
    report = root / '双目CNN模仿学习与纯连续PPO验收.md'
    tmp = report.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(report)
    print(report.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
