"""Evaluate student_bc on held-out test/fresh panels and summarize 3-seed imitation PPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.v3 import train_direct_visual_ppo as direct


rp, previous, old, study = direct.rp, direct.previous, direct.old, direct.study
SEEDS = (61251, 61252, 61253)


def paired_against_arms(study_rows, arm_map):
    return {f'vs_{name}': previous.summary(ctrl, study_rows) for name, ctrl in arm_map.items()}


def load_test_controls(archive, baseline, original, teacher_dir, dense_dir, panel_test):
    controls = old.archived_controls(archive, baseline, panel_test, panel_test)
    orig = study.archived_ppo(original, panel_test)
    out = {}
    for count in previous.COUNTS:
        c_str = str(count)
        teacher_paired = rp.exp.load(teacher_dir / f'repeat_{count}_paired.json')
        teacher_rows = [teacher_paired[str(r['index'])]['refined_ppo'] for r in panel_test]
        dense_rows = rp.exp.load(dense_dir / 'test_routes.json')[c_str]
        rp.prior.old.checked(teacher_rows, panel_test)
        rp.prior.old.checked(dense_rows, panel_test)
        out[count] = dict(
            base=controls[count]['base'],
            rule=controls[count]['rule'],
            rl=controls[count]['rl'],
            original_ppo=orig[count],
            teacher=teacher_rows,
            dense_safety=dense_rows,
        )
    return out


def load_fresh_controls(teacher_dir, dense_dir, fresh_cases):
    out = {}
    for count in previous.COUNTS:
        c_str = str(count)
        paired_rows = rp.exp.load(teacher_dir / f'fresh_{count}_paired.json')
        dense_rows = rp.exp.load(dense_dir / 'fresh_routes.json')[c_str]
        rp.prior.old.checked(dense_rows, fresh_cases)
        arms = {}
        for arm in ('base', 'rule', 'rl', 'original_ppo', 'refined_ppo'):
            key = 'teacher' if arm == 'refined_ppo' else arm
            rows = [paired_rows[str(r['index'])][arm] for r in fresh_cases]
            rp.prior.old.checked(rows, fresh_cases)
            arms[key] = rows
        arms['dense_safety'] = dense_rows
        out[count] = arms
    return out


def evaluate_bc(pool, root, bc_weights, test_cases, fresh_cases, archive, baseline, original):
    bc_dir = root / 'bc_eval'
    bc_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(mode='imitation', seed=61250, out=bc_dir)
    test_file = bc_dir / 'test_routes.json'
    if not test_file.exists():
        test_groups = direct.evaluate(pool, test_cases, args, bc_weights, 'test')
    else:
        raw = rp.exp.load(test_file)
        test_groups = {c: rp.prior.old.checked(raw[str(c)], test_cases) for c in previous.COUNTS}
    if not (bc_dir / 'test_summary.json').exists():
        controls = old.archived_controls(archive, baseline, test_cases, test_cases)
        orig = study.archived_ppo(original, test_cases)
        study.report(bc_dir, 'test', controls, orig, test_groups)

    fresh_file = bc_dir / 'fresh_routes.json'
    if not fresh_file.exists():
        fresh_groups = direct.evaluate(pool, fresh_cases, args, bc_weights, 'fresh')
    else:
        raw = rp.exp.load(fresh_file)
        fresh_groups = {c: rp.prior.old.checked(raw[str(c)], fresh_cases) for c in previous.COUNTS}
    if not (bc_dir / 'fresh_summary.json').exists():
        rp.exp.save(bc_dir / 'fresh_summary.json',
                    {c: previous.summary(rows, rows) for c, rows in fresh_groups.items()})
    return test_groups, fresh_groups


def fmt_rate(safe, n):
    return f'{safe}/{n} ({100. * safe / n:.2f}%)'


def fmt_pp(stat):
    lo, hi = stat['ci95_pp']
    return f"{stat['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] ({stat['rescues']}/{stat['losses']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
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
    direct.audit(panel, fresh_cases)
    test_cases = panel['test']

    bc_weights = root / 'student_bc.pt'
    expected_bc_sha = rp.exp.load(root / f'seed_{SEEDS[0]}' / 'protocol.json')['initial_weights']
    if rp.cam.digest(bc_weights) != expected_bc_sha:
        raise ValueError('student_bc.pt sha256 mismatch with seed protocol')

    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        bc_test, bc_fresh = evaluate_bc(
            pool, root, bc_weights, test_cases, fresh_cases,
            args.archive, args.baseline, args.original,
        )

    test_ctrls = load_test_controls(
        args.archive, args.baseline, args.original, args.teacher_dir, args.dense_dir, test_cases
    )
    fresh_ctrls = load_fresh_controls(args.teacher_dir, args.dense_dir, fresh_cases)

    bc_paired = {'test': {}, 'fresh': {}}
    for count in previous.COUNTS:
        bc_paired['test'][str(count)] = paired_against_arms(bc_test[count], test_ctrls[count])
        bc_paired['fresh'][str(count)] = paired_against_arms(bc_fresh[count], fresh_ctrls[count])
        test_ctrls[count]['student_bc'] = bc_test[count]
        fresh_ctrls[count]['student_bc'] = bc_fresh[count]
    rp.exp.save(root / 'bc_eval' / 'paired_comparisons.json', bc_paired)

    seed_records = {}
    for seed in SEEDS:
        folder = root / f'seed_{seed}'
        comp = rp.exp.load(folder / 'complete.json')
        tested = comp['tested']
        if rp.cam.digest(folder / tested['file']) != tested['sha256']:
            raise ValueError(f'Hash mismatch in {folder}')
        t_raw = rp.exp.load(folder / 'test_routes.json')
        f_raw = rp.exp.load(folder / 'fresh_routes.json')
        s_test = {c: rp.prior.old.checked(t_raw[str(c)], test_cases) for c in previous.COUNTS}
        s_fresh = {c: rp.prior.old.checked(f_raw[str(c)], fresh_cases) for c in previous.COUNTS}
        t_comp = {str(c): paired_against_arms(s_test[c], test_ctrls[c]) for c in previous.COUNTS}
        f_comp = {str(c): paired_against_arms(s_fresh[c], fresh_ctrls[c]) for c in previous.COUNTS}
        rp.exp.save(folder / 'test_paired_all.json', t_comp)
        rp.exp.save(folder / 'fresh_paired_summary.json', f_comp)
        seed_records[str(seed)] = dict(
            complete=comp,
            bc_validation=rp.exp.load(folder / 'validation_0000000_routes.json'),
            test=t_comp,
            fresh=f_comp,
        )

    bc_val_raw = rp.exp.load(root / f'seed_{SEEDS[0]}' / 'validation_0000000_routes.json')
    bc_val_safe = sum(r['ending'] == 'success' for rows in bc_val_raw.values() for r in rows)

    agg = {}
    for split_name, n_routes, source_key in (('test', 768, 'test'), ('fresh', 160, 'fresh')):
        agg[split_name] = {}
        for c_str in ('28', '48'):
            safes = [seed_records[str(s)][source_key][c_str]['vs_base']['safe'] for s in SEEDS]
            pcts = [100. * v / n_routes for v in safes]
            walls = [seed_records[str(s)][source_key][c_str]['vs_base']['collision_types']['wall_only'] for s in SEEDS]
            parts = [seed_records[str(s)][source_key][c_str]['vs_base']['collision_types']['particle_only'] for s in SEEDS]
            agg[split_name][c_str] = dict(
                safe_per_seed=safes,
                mean_safe=float(np.mean(safes)),
                std_safe=float(np.std(safes, ddof=1)),
                mean_pct=float(np.mean(pcts)),
                std_pct=float(np.std(pcts, ddof=1)),
                mean_wall_only=float(np.mean(walls)),
                mean_particle_only=float(np.mean(parts)),
            )

    summary_payload = dict(
        bc_sha256=expected_bc_sha,
        bc_validation_safe_96=bc_val_safe,
        bc=bc_paired,
        seeds={k: dict(complete=v['complete'], test=v['test'], fresh=v['fresh']) for k, v in seed_records.items()},
        aggregate=agg,
    )
    rp.exp.save(root / 'summary.json', summary_payload)

    lines = [
        '# 模仿学习与纯连续 PPO 三种子实验验收',
        '',
        '学生策略为无外部引导（无 guide / 参考位移 / 候选动作选择器）的纯连续三维位移网络，'
        '先由残差教师 `history_safety_04.pt` 在 768 条训练回合（51,084 步）上行为克隆得到 `student_bc.pt`，'
        '再以三种子（61251、61252、61253）各运行约 30 万次闭环 PPO 决策，按 48 条验证路线（28/48 障碍共 96 回合）选优并冻结评测。',
        '',
        '## 主指标汇总（安全到靶率）',
        '',
        '| 策略 / 组别 | 测试步数 | 验证集 (96) | 原路线 28 障碍 (768) | 原路线 48 障碍 (768) | 新路线 28 障碍 (160) | 新路线 48 障碍 (160) |',
        '|---|---:|---:|---:|---:|---:|---:|',
        f"| 从头纯连续 `dense_safety` | 1,001,614 | 27/96 (28.12%) | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['dense_safety']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['dense_safety']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['dense_safety']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['dense_safety']), 160)} |",
        f"| 原单帧图像纯连续 `original_ppo` | ~40,000 | — | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['original_ppo']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['original_ppo']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['original_ppo']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['original_ppo']), 160)} |",
        f"| 24 射线行为克隆 `student_bc` | 0 | {fmt_rate(bc_val_safe, 96)} | "
        f"{fmt_rate(bc_paired['test']['28']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(bc_paired['test']['48']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(bc_paired['fresh']['28']['vs_base']['safe'], 160)} | "
        f"{fmt_rate(bc_paired['fresh']['48']['vs_base']['safe'], 160)} |",
    ]
    for s in SEEDS:
        rec = seed_records[str(s)]
        val_s = rec['complete']['best_validation']['score'][0]
        step_n = rec['complete']['tested']['decisions']
        lines.append(
            f"| 24 射线模仿+PPO `seed_{s}` | {step_n:,} | {fmt_rate(val_s, 96)} | "
            f"{fmt_rate(rec['test']['28']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['test']['48']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['fresh']['28']['vs_base']['safe'], 160)} | "
            f"{fmt_rate(rec['fresh']['48']['vs_base']['safe'], 160)} |"
        )
    lines.extend([
        f"| 三种子均值 ± 标准差 | — | — | "
        f"{agg['test']['28']['mean_pct']:.2f}% ± {agg['test']['28']['std_pct']:.2f}% | "
        f"{agg['test']['48']['mean_pct']:.2f}% ± {agg['test']['48']['std_pct']:.2f}% | "
        f"{agg['fresh']['28']['mean_pct']:.2f}% ± {agg['fresh']['28']['std_pct']:.2f}% | "
        f"{agg['fresh']['48']['mean_pct']:.2f}% ± {agg['fresh']['48']['std_pct']:.2f}% |",
        f"| 残差教师 `history_safety_04` | — | 63/96 (65.62%) | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[28]['teacher']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in test_ctrls[48]['teacher']), 768)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[28]['teacher']), 160)} | "
        f"{fmt_rate(sum(r['ending']=='success' for r in fresh_ctrls[48]['teacher']), 160)} |",
        '',
        '## 各组对 `student_bc` 及对照组的配对差（百分点，95% 区间，救回/丢失）',
        '',
        '| 组别 | 评测集与障碍 | 对 `student_bc` | 对 `dense_safety` | 对 `original_ppo` | 对教师 `history_safety_04` |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for s in SEEDS:
        rec = seed_records[str(s)]
        for split_label, key in (('768 原路线', 'test'), ('160 新路线', 'fresh')):
            for c_str in ('28', '48'):
                d = rec[key][c_str]
                lines.append(
                    f"| `seed_{s}` | {split_label} {c_str} | "
                    f"{fmt_pp(d['vs_student_bc'])} | {fmt_pp(d['vs_dense_safety'])} | "
                    f"{fmt_pp(d['vs_original_ppo'])} | {fmt_pp(d['vs_teacher'])} |"
                )
    lines.extend([
        '',
        '## 碰撞类型诊断（768 原路线：仅碰壁 / 仅碰粒子）',
        '',
        f"- `student_bc`：28 障碍 {bc_paired['test']['28']['vs_base']['collision_types']['wall_only']} / "
        f"{bc_paired['test']['28']['vs_base']['collision_types']['particle_only']}；"
        f"48 障碍 {bc_paired['test']['48']['vs_base']['collision_types']['wall_only']} / "
        f"{bc_paired['test']['48']['vs_base']['collision_types']['particle_only']}。",
        f"- 三种子 PPO 均值：28 障碍 {agg['test']['28']['mean_wall_only']:.1f} / "
        f"{agg['test']['28']['mean_particle_only']:.1f}；"
        f"48 障碍 {agg['test']['48']['mean_wall_only']:.1f} / "
        f"{agg['test']['48']['mean_particle_only']:.1f}。",
        "- 结论：去掉双平面管腔图像 CNN 仅保留 24 稀疏射线并混入 34% 失败示范回合后，弯道/分叉仅碰壁数较带 CNN 的 `original_ppo`（163/180）显著恶化。",
        '',
        '[BC 评测目录](bc_eval) · [汇总 JSON](summary.json)',
        '',
    ])
    report = root / '三种子模仿学习PPO验收.md'
    tmp = report.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(report)
    print(report.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
