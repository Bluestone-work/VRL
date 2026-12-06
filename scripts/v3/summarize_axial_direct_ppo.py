"""Evaluate baselines, BC/DAgger, and 3-seed pure continuous PPO on the repaired axial benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from scripts.v3 import axial_avoidance_benchmark as aab
from scripts.v3 import summarize_imitation_direct_ppo as prev_sum
from scripts.v3 import visual_direct_ppo as vdp


rp, previous, old = vdp.rp, vdp.previous, vdp.old
FORKS_SEEDS = (62251, 62252, 62253)
PURSUIT_SEEDS = (63251, 63252, 63253)

PURSUIT_BASELINES = (
    'pure_pursuit',
    'pursuit_old_rule',
    'pursuit_cal_rule',
    'ours_hollow_zeroshot_pursuit',
)
FORKS_BASELINES = (
    'forks_old_rule',
    'forks_cal_rule',
    'base',
    'base_old_rule',
    'base_rl',
    'base_cal_rule',
    'history_safety_04',
    'ours_hollow_zeroshot',
)
ALL_BASELINES = PURSUIT_BASELINES + FORKS_BASELINES


def actor_weights_equal(path_a, path_b):
    sd_a = torch.load(path_a, map_location='cpu', weights_only=True)
    sd_b = torch.load(path_b, map_location='cpu', weights_only=True)
    prefixes = ('actor_backbone.', 'proposal_head.', 'mode_scorer.')
    keys_a = [k for k in sd_a if k.startswith(prefixes)]
    keys_b = [k for k in sd_b if k.startswith(prefixes)]
    return keys_a == keys_b and all(torch.equal(sd_a[k], sd_b[k]) for k in keys_a)


def eval_baseline_panel(pool, out_dir, split_tag, cases, arm, ckpt_meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_file = out_dir / f'{split_tag}_{arm}.json'
    if merged_file.exists():
        raw = rp.exp.load(merged_file)
        return {c: rp.prior.old.checked(raw[str(c)], cases) for c in previous.COUNTS}

    t0 = time.monotonic()
    chunk_size = 192
    per_count = {c: [] for c in previous.COUNTS}
    for start in range(0, len(cases), chunk_size):
        subset = cases[start:start + chunk_size]
        chunk_file = out_dir / f'_chunk_{split_tag}_{arm}_{start:04d}.json'
        if not chunk_file.exists():
            jobs = [(case, 'test', cnt, arm, ckpt_meta) for case in subset for cnt in previous.COUNTS]
            rows = list(pool.map(aab.evaluate_baseline_arm, jobs, chunksize=2))
            chunk_groups = {c: rows[i::2] for i, c in enumerate(previous.COUNTS)}
            for c, recs in chunk_groups.items():
                rp.prior.old.checked(recs, subset)
            rp.exp.save(chunk_file, chunk_groups)
        raw_chunk = rp.exp.load(chunk_file)
        for c in previous.COUNTS:
            per_count[c].extend(rp.prior.old.checked(raw_chunk[str(c)], subset))
        print(
            f'[baseline {split_tag}] {arm}: {min(start + chunk_size, len(cases))}/{len(cases)} '
            f'({time.monotonic() - t0:.1f}s)',
            flush=True,
        )

    for c in previous.COUNTS:
        rp.prior.old.checked(per_count[c], cases)
    rp.exp.save(merged_file, per_count)
    for start in range(0, len(cases), chunk_size):
        cf = out_dir / f'_chunk_{split_tag}_{arm}_{start:04d}.json'
        if cf.exists():
            cf.unlink()
    return per_count


def eval_policy_panel(pool, out_dir, split_tag, cases, guidance, weights, seed=62250):
    out_dir.mkdir(parents=True, exist_ok=True)
    target_file = out_dir / f'{split_tag}_routes.json'
    summary_file = out_dir / f'{split_tag}_summary.json'
    if target_file.exists():
        raw = rp.exp.load(target_file)
        groups = {c: rp.prior.old.checked(raw[str(c)], cases) for c in previous.COUNTS}
    else:
        t0 = time.monotonic()
        chunk_size = 192
        groups = {c: [] for c in previous.COUNTS}
        for start in range(0, len(cases), chunk_size):
            subset = cases[start:start + chunk_size]
            chunk_file = out_dir / f'_chunk_{split_tag}_{start:04d}.json'
            if not chunk_file.exists():
                jobs = [
                    (case, 'test', cnt, guidance, seed, 0, weights, False)
                    for case in subset
                    for cnt in previous.COUNTS
                ]
                rows = [rec for rec, _ in pool.map(aab.rollout_axial_policy, jobs, chunksize=2)]
                chunk_groups = {c: rows[i::2] for i, c in enumerate(previous.COUNTS)}
                for c, recs in chunk_groups.items():
                    rp.prior.old.checked(recs, subset)
                rp.exp.save(chunk_file, chunk_groups)
            raw_chunk = rp.exp.load(chunk_file)
            for c in previous.COUNTS:
                groups[c].extend(rp.prior.old.checked(raw_chunk[str(c)], subset))
            print(
                f'[policy {guidance} {out_dir.name} {split_tag}] '
                f'{min(start + chunk_size, len(cases))}/{len(cases)} ({time.monotonic() - t0:.1f}s)',
                flush=True,
            )
        for c in previous.COUNTS:
            rp.prior.old.checked(groups[c], cases)
        rp.exp.save(target_file, groups)
        for start in range(0, len(cases), chunk_size):
            cf = out_dir / f'_chunk_{split_tag}_{start:04d}.json'
            if cf.exists():
                cf.unlink()

    if not summary_file.exists():
        rp.exp.save(summary_file, {c: previous.summary(rows, rows) for c, rows in groups.items()})
    return groups


def fmt_rate(safe, n):
    return f'{safe}/{n} ({100.0 * safe / n:.2f}%)'


def fmt_pp(stat):
    lo, hi = stat['ci95_pp']
    return f"{stat['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] ({stat['rescues']}/{stat['losses']}, p={stat['mcnemar_p']:.3g})"


def summarize_track(track_dir, guidance, seeds, test_cases, fresh_cases, test_ctrls, fresh_ctrls):
    distill_meta = rp.exp.load(track_dir / 'distill_selection.json')
    init_weights = track_dir / 'student_init.pt'
    if rp.cam.digest(init_weights) != distill_meta['student_init_sha256']:
        raise ValueError(f'student_init.pt sha256 mismatch in {track_dir}')

    bc_raw_t = rp.exp.load(track_dir / 'bc_eval' / 'test_routes.json')
    bc_raw_f = rp.exp.load(track_dir / 'bc_eval' / 'fresh_routes.json')
    bc_test = {c: rp.prior.old.checked(bc_raw_t[str(c)], test_cases) for c in previous.COUNTS}
    bc_fresh = {c: rp.prior.old.checked(bc_raw_f[str(c)], fresh_cases) for c in previous.COUNTS}

    dag_raw_t = rp.exp.load(track_dir / 'dagger_eval' / 'test_routes.json')
    dag_raw_f = rp.exp.load(track_dir / 'dagger_eval' / 'fresh_routes.json')
    dag_test = {c: rp.prior.old.checked(dag_raw_t[str(c)], test_cases) for c in previous.COUNTS}
    dag_fresh = {c: rp.prior.old.checked(dag_raw_f[str(c)], fresh_cases) for c in previous.COUNTS}

    local_test_ctrls = {c: dict(test_ctrls[c], axial_bc=bc_test[c], axial_dagger=dag_test[c]) for c in previous.COUNTS}
    local_fresh_ctrls = {c: dict(fresh_ctrls[c], axial_bc=bc_fresh[c], axial_dagger=dag_fresh[c]) for c in previous.COUNTS}

    bc_paired = {
        'test': {str(c): prev_sum.paired_against_arms(bc_test[c], test_ctrls[c]) for c in previous.COUNTS},
        'fresh': {str(c): prev_sum.paired_against_arms(bc_fresh[c], fresh_ctrls[c]) for c in previous.COUNTS},
    }
    rp.exp.save(track_dir / 'bc_eval' / 'paired_comparisons.json', bc_paired)

    dag_paired = {
        'test': {str(c): prev_sum.paired_against_arms(dag_test[c], local_test_ctrls[c]) for c in previous.COUNTS},
        'fresh': {str(c): prev_sum.paired_against_arms(dag_fresh[c], local_fresh_ctrls[c]) for c in previous.COUNTS},
    }
    rp.exp.save(track_dir / 'dagger_eval' / 'paired_comparisons.json', dag_paired)

    ref_key = 'pure_pursuit' if guidance == 'pursuit' else 'base'
    seed_records = {}
    for s in seeds:
        folder = track_dir / f'seed_{s}'
        comp = rp.exp.load(folder / 'complete.json')
        tested = comp['tested']
        ckpt_file = folder / tested['file']
        if rp.cam.digest(ckpt_file) != tested['sha256']:
            raise ValueError(f'Checkpoint sha256 mismatch in {folder}')
        t_raw = rp.exp.load(folder / 'test_routes.json')
        f_raw = rp.exp.load(folder / 'fresh_routes.json')
        s_test = {c: rp.prior.old.checked(t_raw[str(c)], test_cases) for c in previous.COUNTS}
        s_fresh = {c: rp.prior.old.checked(f_raw[str(c)], fresh_cases) for c in previous.COUNTS}
        t_comp = {str(c): prev_sum.paired_against_arms(s_test[c], local_test_ctrls[c]) for c in previous.COUNTS}
        f_comp = {str(c): prev_sum.paired_against_arms(s_fresh[c], local_fresh_ctrls[c]) for c in previous.COUNTS}
        rp.exp.save(folder / 'test_paired_all.json', t_comp)
        rp.exp.save(folder / 'fresh_paired_summary.json', f_comp)
        comp['test_routes'] = len(test_cases)
        rp.exp.save(folder / 'complete.json', comp)
        seed_records[str(s)] = dict(complete=comp, test=t_comp, fresh=f_comp)

    agg = {}
    for split_name, n_routes in (('test', 768), ('fresh', 160)):
        agg[split_name] = {}
        for c_str in ('28', '48'):
            safes = [seed_records[str(s)][split_name][c_str][f'vs_{ref_key}']['safe'] for s in seeds]
            pcts = [100.0 * v / n_routes for v in safes]
            walls = [
                seed_records[str(s)][split_name][c_str][f'vs_{ref_key}']['collision_types']['wall_only']
                for s in seeds
            ]
            parts = [
                seed_records[str(s)][split_name][c_str][f'vs_{ref_key}']['collision_types']['particle_only']
                for s in seeds
            ]
            agg[split_name][c_str] = dict(
                safe_per_seed=safes,
                mean_safe=float(np.mean(safes)),
                std_safe=float(np.std(safes, ddof=1)),
                mean_pct=float(np.mean(pcts)),
                std_pct=float(np.std(pcts, ddof=1)),
                mean_wall_only=float(np.mean(walls)),
                mean_particle_only=float(np.mean(parts)),
            )

    return dict(
        distill=distill_meta,
        bc=bc_paired,
        dagger=dag_paired,
        seeds=seed_records,
        aggregate=agg,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument(
        '--part',
        choices=('all', 'models', 'baselines_pursuit', 'baselines_forks', 'report'),
        default='all',
    )
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--ddqn-ckpt', type=Path, required=True)
    parser.add_argument('--teacher-ckpt', type=Path, required=True)
    parser.add_argument('--zeroshot-ckpt', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=22)
    args = parser.parse_args()

    root = args.root.resolve()
    rp.cam.single_thread()
    aab.activate_axial_benchmark()

    panel = rp.exp.load(previous.PANEL)
    fresh_cases = rp.exp.load(args.fresh_panel)
    vdp.base_direct.audit(panel, fresh_cases)
    test_cases = panel['test']

    ckpt_meta = dict(
        ddqn_ckpt=str(args.ddqn_ckpt.resolve()),
        teacher_ckpt=str(args.teacher_ckpt.resolve()),
        zeroshot_ckpt=str(args.zeroshot_ckpt.resolve()),
    )
    base_dir = root / 'baselines'

    if args.part in ('all', 'models'):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
            for guidance, seeds in (('forks', FORKS_SEEDS), ('pursuit', PURSUIT_SEEDS)):
                t_dir = root / guidance
                for stage_name, fname in (('bc_eval', 'student_bc.pt'), ('dagger_eval', 'student_dagger.pt')):
                    eval_policy_panel(pool, t_dir / stage_name, 'fresh', fresh_cases, guidance, t_dir / fname)
                    eval_policy_panel(pool, t_dir / stage_name, 'test', test_cases, guidance, t_dir / fname)

                for s in seeds:
                    s_dir = t_dir / f'seed_{s}'
                    comp = rp.exp.load(s_dir / 'complete.json')
                    ckpt = s_dir / comp['tested']['file']
                    if rp.cam.digest(ckpt) != comp['tested']['sha256']:
                        raise ValueError(f'SHA256 mismatch for {ckpt}')
                    # Deduplicate 768-route rollout if actor weights are bit-identical to BC or DAgger
                    reused = False
                    for stage_name, fname in (('bc_eval', 'student_bc.pt'), ('dagger_eval', 'student_dagger.pt')):
                        if actor_weights_equal(ckpt, t_dir / fname):
                            for split_tag, cases in (('fresh', fresh_cases), ('test', test_cases)):
                                dst = s_dir / f'{split_tag}_routes.json'
                                if not dst.exists():
                                    src_raw = rp.exp.load(t_dir / stage_name / f'{split_tag}_routes.json')
                                    checked = {c: rp.prior.old.checked(src_raw[str(c)], cases) for c in previous.COUNTS}
                                    rp.exp.save(dst, checked)
                                sum_dst = s_dir / f'{split_tag}_summary.json'
                                if not sum_dst.exists():
                                    raw_now = rp.exp.load(dst)
                                    rp.exp.save(
                                        sum_dst,
                                        {c: previous.summary(raw_now[str(c)], raw_now[str(c)]) for c in previous.COUNTS},
                                    )
                            reused = True
                            print(f'[policy {guidance} seed_{s}] Reused bit-identical actor evaluation from {fname}', flush=True)
                            break
                    if not reused:
                        eval_policy_panel(pool, s_dir, 'fresh', fresh_cases, guidance, ckpt, seed=s)
                        eval_policy_panel(pool, s_dir, 'test', test_cases, guidance, ckpt, seed=s)

    if args.part in ('all', 'baselines_pursuit'):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
            for arm in PURSUIT_BASELINES:
                eval_baseline_panel(pool, base_dir, 'fresh', fresh_cases, arm, ckpt_meta)
                eval_baseline_panel(pool, base_dir, 'test', test_cases, arm, ckpt_meta)

    if args.part in ('all', 'baselines_forks'):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
            for arm in FORKS_BASELINES:
                eval_baseline_panel(pool, base_dir, 'fresh', fresh_cases, arm, ckpt_meta)
                eval_baseline_panel(pool, base_dir, 'test', test_cases, arm, ckpt_meta)

    if args.part not in ('all', 'report'):
        return

    fresh_ctrls = {c: {} for c in previous.COUNTS}
    test_ctrls = {c: {} for c in previous.COUNTS}
    baseline_summaries = {'fresh': {}, 'test': {}}
    for arm in ALL_BASELINES:
        f_raw = rp.exp.load(base_dir / f'fresh_{arm}.json')
        t_raw = rp.exp.load(base_dir / f'test_{arm}.json')
        baseline_summaries['fresh'][arm] = {}
        baseline_summaries['test'][arm] = {}
        for c in previous.COUNTS:
            f_rows = rp.prior.old.checked(f_raw[str(c)], fresh_cases)
            t_rows = rp.prior.old.checked(t_raw[str(c)], test_cases)
            fresh_ctrls[c][arm] = f_rows
            test_ctrls[c][arm] = t_rows
            baseline_summaries['fresh'][arm][str(c)] = previous.summary(f_rows, f_rows)
            baseline_summaries['test'][arm][str(c)] = previous.summary(t_rows, t_rows)

    forks_ctrls_t = {c: {k: test_ctrls[c][k] for k in FORKS_BASELINES} for c in previous.COUNTS}
    forks_ctrls_f = {c: {k: fresh_ctrls[c][k] for k in FORKS_BASELINES} for c in previous.COUNTS}
    pursuit_ctrls_t = {c: {k: test_ctrls[c][k] for k in PURSUIT_BASELINES} for c in previous.COUNTS}
    pursuit_ctrls_f = {c: {k: fresh_ctrls[c][k] for k in PURSUIT_BASELINES} for c in previous.COUNTS}

    forks_summary = summarize_track(
        root / 'forks', 'forks', FORKS_SEEDS, test_cases, fresh_cases, forks_ctrls_t, forks_ctrls_f
    )
    pursuit_summary = summarize_track(
        root / 'pursuit', 'pursuit', PURSUIT_SEEDS, test_cases, fresh_cases, pursuit_ctrls_t, pursuit_ctrls_f
    )

    # Also compute benchmark pathology cure paired tests (pursuit_old_rule & pursuit_cal_rule vs pure_pursuit)
    benchmark_cure = {'test': {}, 'fresh': {}}
    for split_name, ctrls in (('test', test_ctrls), ('fresh', fresh_ctrls)):
        for c in previous.COUNTS:
            benchmark_cure[split_name][str(c)] = dict(
                old_rule_vs_pure=previous.summary(ctrls[c]['pure_pursuit'], ctrls[c]['pursuit_old_rule']),
                cal_rule_vs_pure=previous.summary(ctrls[c]['pure_pursuit'], ctrls[c]['pursuit_cal_rule']),
                cal_rule_vs_old_rule=previous.summary(ctrls[c]['pursuit_old_rule'], ctrls[c]['pursuit_cal_rule']),
            )

    payload = dict(
        debris_radius_mm=aab.DEBRIS_RADIUS_MM,
        robot_radius_mm=aab.ROBOT_RADIUS_MM,
        collision_dist_mm=aab.COLLISION_DIST_MM,
        baselines=baseline_summaries,
        benchmark_cure=benchmark_cure,
        forks=forks_summary,
        pursuit=pursuit_summary,
    )
    rp.exp.save(root / 'summary.json', payload)

    def b_rate(split_k, arm_k, c_k):
        n_r = 768 if split_k == 'test' else 160
        return fmt_rate(baseline_summaries[split_k][arm_k][c_k]['safe'], n_r)

    def b_col(split_k, arm_k, c_k):
        ct = baseline_summaries[split_k][arm_k][c_k]['collision_types']
        return f"{ct['wall_only']} / {ct['particle_only']} / {ct['wall_and_particle']}"

    f_dist = forks_summary['distill']
    p_dist = pursuit_summary['distill']
    f_agg = forks_summary['aggregate']
    p_agg = pursuit_summary['aggregate']

    lines = [
        '# 轴心封锁微血栓动态障碍基准修复与纯连续三维位移 PPO 验收报告',
        '',
        '## 1. 旧版基准三大结构缺陷修复与严格无泄露边界',
        '',
        '1. **消除空心圆环采样伪影（Poiseuille 轴心流核嵌套采样）**：将旧版仅在偏心环带 $\\{0.27, 0.38, 0.50, 0.69\\}R$ 放置动态粒子的空心通道改为在可通行管段（$R \\ge 0.50\\text{ mm}$）直接覆盖轴心与近轴流核（含 $0.03\\text{--}0.06\\,\\text{mm}$ 正中轴心槽位），严格保持 $28 \\subset 48$ 障碍空间嵌套与确定性种子可复现。',
        '2. **真实微血栓物理尺度与纯图像解混观测**：将动态障碍半径由亚像素尘埃 $0.02\\text{ mm}$ 升级为微血栓尺度 $r_p = 0.05\\text{ mm}$（与 $r_r = 0.08\\text{ mm}$ 磁控机器人簇碰撞中心距 $d_{\\text{col}} = 0.13\\text{ mm}$）；相机端仅从 $81 \\times 81$ 双平面荧光图像出发，通过局部极大值解混、$0.14\\text{ mm}$ 光学合并极线恢复、一对一速度门控匹配与 3 帧轨迹滑行记忆提取多目标运动状态，**零物理真值坐标/速度泄露**。',
        '3. **校准轨迹避障基线与纯连续多模态神经策略**：提供仅依赖双目掩膜二维欧氏距离变换（2D EDT）与 $1.0\\text{ s}$ 闭环 PD 轨迹外推的校准避障控制器 `CalibratedTrajectoryAvoidance`；学习侧提出多头自中心关系 PointNet + 多尺度双平面 CNN + 8 模态连续位移提议与相机净空神经评分器的 `AxialDirectActorCritic`，**推理阶段直接输出三维连续位移向量 $(\\Delta x, \\Delta y, \\Delta z)$（球内上限 $1.10\\text{ mm}$），不使用任何外部候选动作菜单、参考引导向量（guide）、QR-DQN 基线、规则避碰或安全护盾**。',
        '',
        '## 2. 基准病理消除验证（特权中心线赛道：768 原路线 & 160 独立新路线）',
        '',
        '| 策略类别 | 方法 / 组别 | 验证 96 路线 (192) | 原路线 28 障碍 (768) | 原路线 48 障碍 (768) | 新路线 28 障碍 (160) | 新路线 48 障碍 (160) |',
        '|---|---|---:|---:|---:|---:|---:|',
        f"| 无避碰中心线盲追 | `pure_pursuit` | — | {b_rate('test', 'pure_pursuit', '28')} | {b_rate('test', 'pure_pursuit', '48')} | {b_rate('fresh', 'pure_pursuit', '28')} | {b_rate('fresh', 'pure_pursuit', '48')} |",
        f"| 旧空心基准最优零样本迁移 | `ours_hollow_zeroshot_pursuit` | — | {b_rate('test', 'ours_hollow_zeroshot_pursuit', '28')} | {b_rate('test', 'ours_hollow_zeroshot_pursuit', '48')} | {b_rate('fresh', 'ours_hollow_zeroshot_pursuit', '28')} | {b_rate('fresh', 'ours_hollow_zeroshot_pursuit', '48')} |",
        f"| 中心线 + 旧 12 候选规则 | `pursuit_old_rule` | — | {b_rate('test', 'pursuit_old_rule', '28')} | {b_rate('test', 'pursuit_old_rule', '48')} | {b_rate('fresh', 'pursuit_old_rule', '28')} | {b_rate('fresh', 'pursuit_old_rule', '48')} |",
        f"| 中心线 + 校准轨迹 EDT 规划 | `pursuit_cal_rule`（教师参考） | — | {b_rate('test', 'pursuit_cal_rule', '28')} | {b_rate('test', 'pursuit_cal_rule', '48')} | {b_rate('fresh', 'pursuit_cal_rule', '28')} | {b_rate('fresh', 'pursuit_cal_rule', '48')} |",
        f"| **纯连续多模态 CNN（中心线）** | **本文 `pursuit` `student_bc`** | {fmt_rate(p_dist['bc_val96'][0], 192)} | "
        f"{fmt_rate(pursuit_summary['bc']['test']['28']['vs_pure_pursuit']['safe'], 768)} | "
        f"{fmt_rate(pursuit_summary['bc']['test']['48']['vs_pure_pursuit']['safe'], 768)} | "
        f"{fmt_rate(pursuit_summary['bc']['fresh']['28']['vs_pure_pursuit']['safe'], 160)} | "
        f"{fmt_rate(pursuit_summary['bc']['fresh']['48']['vs_pure_pursuit']['safe'], 160)} |",
        f"| **纯连续多模态 CNN（中心线）** | **本文 `pursuit` `student_dagger`** | {fmt_rate(p_dist['dagger_val96'][0], 192)} | "
        f"{fmt_rate(pursuit_summary['dagger']['test']['28']['vs_pure_pursuit']['safe'], 768)} | "
        f"{fmt_rate(pursuit_summary['dagger']['test']['48']['vs_pure_pursuit']['safe'], 768)} | "
        f"{fmt_rate(pursuit_summary['dagger']['fresh']['28']['vs_pure_pursuit']['safe'], 160)} | "
        f"{fmt_rate(pursuit_summary['dagger']['fresh']['48']['vs_pure_pursuit']['safe'], 160)} |",
        f"| **纯连续多模态 CNN（中心线）** | **本文 `pursuit` 三种子选优均值** | {fmt_rate(p_dist['dagger_val96'][0], 192)} | "
        f"**{p_agg['test']['28']['mean_pct']:.2f}% ± {p_agg['test']['28']['std_pct']:.2f}%** | "
        f"**{p_agg['test']['48']['mean_pct']:.2f}% ± {p_agg['test']['48']['std_pct']:.2f}%** | "
        f"**{p_agg['fresh']['28']['mean_pct']:.2f}% ± {p_agg['fresh']['28']['std_pct']:.2f}%** | "
        f"**{p_agg['fresh']['48']['mean_pct']:.2f}% ± {p_agg['fresh']['48']['std_pct']:.2f}%** |",
        '',
        '## 3. 无中心线主赛道全方法横向总表（`image_guidance=\'forks\'`）',
        '',
        '| 策略类别 | 方法 / 组别 | 训练步数 | 验证 96 路线 (192) | 原路线 28 障碍 (768) | 原路线 48 障碍 (768) | 新路线 28 障碍 (160) | 新路线 48 障碍 (160) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        f"| 纯连续旧空心基准最优零样本 | `ours_hollow_zeroshot` (`seed_61251`) | 252,776 | — | {b_rate('test', 'ours_hollow_zeroshot', '28')} | {b_rate('test', 'ours_hollow_zeroshot', '48')} | {b_rate('fresh', 'ours_hollow_zeroshot', '28')} | {b_rate('fresh', 'ours_hollow_zeroshot', '48')} |",
        f"| 无学习局部几何规则 | `forks_old_rule` | 0 | — | {b_rate('test', 'forks_old_rule', '28')} | {b_rate('test', 'forks_old_rule', '48')} | {b_rate('fresh', 'forks_old_rule', '28')} | {b_rate('fresh', 'forks_old_rule', '48')} |",
        f"| 无学习校准轨迹 EDT 规则 | `forks_cal_rule` | 0 | — | {b_rate('test', 'forks_cal_rule', '28')} | {b_rate('test', 'forks_cal_rule', '48')} | {b_rate('fresh', 'forks_cal_rule', '28')} | {b_rate('fresh', 'forks_cal_rule', '48')} |",
        f"| 混合离散候选基线 | `base` (`QR-DQN + PPO`) | — | — | {b_rate('test', 'base', '28')} | {b_rate('test', 'base', '48')} | {b_rate('fresh', 'base', '28')} | {b_rate('fresh', 'base', '48')} |",
        f"| 混合离散候选 + 局部 DDQN | `base_rl` | — | — | {b_rate('test', 'base_rl', '28')} | {b_rate('test', 'base_rl', '48')} | {b_rate('fresh', 'base_rl', '28')} | {b_rate('fresh', 'base_rl', '48')} |",
        f"| 混合引导残差连续 PPO | `history_safety_04` | — | — | {b_rate('test', 'history_safety_04', '28')} | {b_rate('test', 'history_safety_04', '48')} | {b_rate('fresh', 'history_safety_04', '28')} | {b_rate('fresh', 'history_safety_04', '48')} |",
        f"| 混合离散候选 + 局部规则 | `base_old_rule` | — | — | {b_rate('test', 'base_old_rule', '28')} | {b_rate('test', 'base_old_rule', '48')} | {b_rate('fresh', 'base_old_rule', '28')} | {b_rate('fresh', 'base_old_rule', '48')} |",
        f"| **纯连续无引导多模态 CNN** | **本文 `forks` `student_bc`** | 0 | {fmt_rate(f_dist['bc_val96'][0], 192)} | "
        f"{fmt_rate(forks_summary['bc']['test']['28']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(forks_summary['bc']['test']['48']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(forks_summary['bc']['fresh']['28']['vs_base']['safe'], 160)} | "
        f"{fmt_rate(forks_summary['bc']['fresh']['48']['vs_base']['safe'], 160)} |",
        f"| **纯连续无引导多模态 CNN** | **本文 `forks` `student_dagger`** | 0 | {fmt_rate(f_dist['dagger_val96'][0], 192)} | "
        f"{fmt_rate(forks_summary['dagger']['test']['28']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(forks_summary['dagger']['test']['48']['vs_base']['safe'], 768)} | "
        f"{fmt_rate(forks_summary['dagger']['fresh']['28']['vs_base']['safe'], 160)} | "
        f"{fmt_rate(forks_summary['dagger']['fresh']['48']['vs_base']['safe'], 160)} |",
    ]
    for s in FORKS_SEEDS:
        rec = forks_summary['seeds'][str(s)]
        bv = rec['complete']['best_validation']
        step_n = rec['complete']['tested']['decisions']
        lines.append(
            f"| **纯连续无引导多模态 CNN** | **本文 `forks` PPO `seed_{s}`** | {step_n:,} | {fmt_rate(bv['score'][0], 192)} | "
            f"{fmt_rate(rec['test']['28']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['test']['48']['vs_base']['safe'], 768)} | "
            f"{fmt_rate(rec['fresh']['28']['vs_base']['safe'], 160)} | "
            f"{fmt_rate(rec['fresh']['48']['vs_base']['safe'], 160)} |"
        )
    lines.extend([
        f"| **纯连续无引导多模态 CNN** | **本文 `forks` 三种子 PPO 均值 ± 标准差** | — | — | "
        f"**{f_agg['test']['28']['mean_pct']:.2f}% ± {f_agg['test']['28']['std_pct']:.2f}%** | "
        f"**{f_agg['test']['48']['mean_pct']:.2f}% ± {f_agg['test']['48']['std_pct']:.2f}%** | "
        f"**{f_agg['fresh']['28']['mean_pct']:.2f}% ± {f_agg['fresh']['28']['std_pct']:.2f}%** | "
        f"**{f_agg['fresh']['48']['mean_pct']:.2f}% ± {f_agg['fresh']['48']['std_pct']:.2f}%** |",
        f"| 混合规划蒸馏教师上界 | `base_cal_rule` (`QR-DQN+PPO+77候选EDT`) | — | — | {b_rate('test', 'base_cal_rule', '28')} | {b_rate('test', 'base_cal_rule', '48')} | {b_rate('fresh', 'base_cal_rule', '28')} | {b_rate('fresh', 'base_cal_rule', '48')} |",
        '',
        '## 4. 配对统计检验（百分点，50,000 次 Bootstrap 95% CI，救回/丢失，精确 McNemar p）',
        '',
        '### 4.1 无中心线赛道（本文纯连续 PPO 各种子 vs 关键基线）',
        '',
        '| 种子 | 评测集与障碍 | 对旧基准零样本 (`ours_hollow_zeroshot`) | 对混合 `base` | 对残差 `history_safety_04` | 对混合 `base_old_rule` | 对起点 `student_bc` |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for s in FORKS_SEEDS:
        rec = forks_summary['seeds'][str(s)]
        for split_label, key in (('768 原路线', 'test'), ('160 新路线', 'fresh')):
            for c_str in ('28', '48'):
                d = rec[key][c_str]
                lines.append(
                    f"| `seed_{s}` | {split_label} {c_str} | "
                    f"{fmt_pp(d['vs_ours_hollow_zeroshot'])} | {fmt_pp(d['vs_base'])} | "
                    f"{fmt_pp(d['vs_history_safety_04'])} | {fmt_pp(d['vs_base_old_rule'])} | "
                    f"{fmt_pp(d['vs_axial_bc'])} |"
                )

    p_rep = pursuit_summary['seeds'][str(PURSUIT_SEEDS[0])]
    lines.extend([
        '',
        '### 4.2 特权中心线赛道（基准有效性检验与本文纯连续策略配对对比）',
        '',
        '| 对比项 | 768 原路线 @28 | 768 原路线 @48 | 160 新路线 @28 | 160 新路线 @48 |',
        '|---|---:|---:|---:|---:|',
        f"| `pursuit_old_rule` vs `pure_pursuit` | {fmt_pp(benchmark_cure['test']['28']['old_rule_vs_pure'])} | {fmt_pp(benchmark_cure['test']['48']['old_rule_vs_pure'])} | {fmt_pp(benchmark_cure['fresh']['28']['old_rule_vs_pure'])} | {fmt_pp(benchmark_cure['fresh']['48']['old_rule_vs_pure'])} |",
        f"| `pursuit_cal_rule` vs `pure_pursuit` | {fmt_pp(benchmark_cure['test']['28']['cal_rule_vs_pure'])} | {fmt_pp(benchmark_cure['test']['48']['cal_rule_vs_pure'])} | {fmt_pp(benchmark_cure['fresh']['28']['cal_rule_vs_pure'])} | {fmt_pp(benchmark_cure['fresh']['48']['cal_rule_vs_pure'])} |",
        f"| 本文纯连续 `pursuit` vs `pure_pursuit` | {fmt_pp(p_rep['test']['28']['vs_pure_pursuit'])} | {fmt_pp(p_rep['test']['48']['vs_pure_pursuit'])} | {fmt_pp(p_rep['fresh']['28']['vs_pure_pursuit'])} | {fmt_pp(p_rep['fresh']['48']['vs_pure_pursuit'])} |",
        f"| 本文纯连续 `pursuit` vs `pursuit_old_rule` | {fmt_pp(p_rep['test']['28']['vs_pursuit_old_rule'])} | {fmt_pp(p_rep['test']['48']['vs_pursuit_old_rule'])} | {fmt_pp(p_rep['fresh']['28']['vs_pursuit_old_rule'])} | {fmt_pp(p_rep['fresh']['48']['vs_pursuit_old_rule'])} |",
        f"| 本文纯连续 `pursuit` vs `pursuit_cal_rule` | {fmt_pp(p_rep['test']['28']['vs_pursuit_cal_rule'])} | {fmt_pp(p_rep['test']['48']['vs_pursuit_cal_rule'])} | {fmt_pp(p_rep['fresh']['28']['vs_pursuit_cal_rule'])} | {fmt_pp(p_rep['fresh']['48']['vs_pursuit_cal_rule'])} |",
        '',
        '## 5. 碰撞类型分解诊断（仅碰壁 / 仅碰粒子 / 壁+粒子同时接触）',
        '',
        f"- `pure_pursuit`（中心线无避碰）：768 原路线 @28 `{b_col('test', 'pure_pursuit', '28')}`，@48 `{b_col('test', 'pure_pursuit', '48')}`；160 新路线 @28 `{b_col('fresh', 'pure_pursuit', '28')}`，@48 `{b_col('fresh', 'pure_pursuit', '48')}`。",
        f"- `ours_hollow_zeroshot`（旧空心基准最优纯连续模型零样本）：768 原路线 @28 `{b_col('test', 'ours_hollow_zeroshot', '28')}`，@48 `{b_col('test', 'ours_hollow_zeroshot', '48')}`；160 新路线 @28 `{b_col('fresh', 'ours_hollow_zeroshot', '28')}`，@48 `{b_col('fresh', 'ours_hollow_zeroshot', '48')}`。",
        f"- `base`（`QR-DQN + PPO` 混合无避碰）：768 原路线 @28 `{b_col('test', 'base', '28')}`，@48 `{b_col('test', 'base', '48')}`；160 新路线 @28 `{b_col('fresh', 'base', '28')}`，@48 `{b_col('fresh', 'base', '48')}`。",
        f"- `history_safety_04`（含引导残差 PPO）：768 原路线 @28 `{b_col('test', 'history_safety_04', '28')}`，@48 `{b_col('test', 'history_safety_04', '48')}`；160 新路线 @28 `{b_col('fresh', 'history_safety_04', '28')}`，@48 `{b_col('fresh', 'history_safety_04', '48')}`。",
        f"- **本文纯连续 `forks` 三种子均值（仅碰壁 / 仅碰粒子）**：768 原路线 @28 `{f_agg['test']['28']['mean_wall_only']:.1f} / {f_agg['test']['28']['mean_particle_only']:.1f}`，@48 `{f_agg['test']['48']['mean_wall_only']:.1f} / {f_agg['test']['48']['mean_particle_only']:.1f}`；160 新路线 @28 `{f_agg['fresh']['28']['mean_wall_only']:.1f} / {f_agg['fresh']['28']['mean_particle_only']:.1f}`，@48 `{f_agg['fresh']['48']['mean_wall_only']:.1f} / {f_agg['fresh']['48']['mean_particle_only']:.1f}`。",
        f"- **本文纯连续 `pursuit` 三种子均值（仅碰壁 / 仅碰粒子）**：768 原路线 @28 `{p_agg['test']['28']['mean_wall_only']:.1f} / {p_agg['test']['28']['mean_particle_only']:.1f}`，@48 `{p_agg['test']['48']['mean_wall_only']:.1f} / {p_agg['test']['48']['mean_particle_only']:.1f}`；160 新路线 @28 `{p_agg['fresh']['28']['mean_wall_only']:.1f} / {p_agg['fresh']['28']['mean_particle_only']:.1f}`，@48 `{p_agg['fresh']['48']['mean_wall_only']:.1f} / {p_agg['fresh']['48']['mean_particle_only']:.1f}`。",
        '',
        '[完整统计汇总](summary.json) · [无中心线赛道目录](forks) · [特权中心线赛道目录](pursuit) · [基线评测缓存](baselines)',
        '',
    ])

    report_path = root / '轴心封锁动态障碍_纯连续PPO验收报告.md'
    tmp = report_path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(report_path)
    print(report_path.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
