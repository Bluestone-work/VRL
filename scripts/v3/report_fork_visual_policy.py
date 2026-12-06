"""Paired evaluation of the frozen sparse-landmark visual steering policies."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import fork_visual_policy_search as exp

OUT = exp.OUT
LABEL = dict(rule='原视觉规则', fixed='验证选出的固定策略', learned='回报优化转向',
             gate='蒙特卡洛接管策略', other_seed='另一个搜索种子', initial='转向策略初始权重',
             early='固定提前恢复')
FLOW = dict(weak='弱流', strong='强流', jump='阶跃流', pulse='脉动流')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_control(pool, panel):
    frozen = exp.load(exp.OLD / 'historical_development' / 'selection.json')
    for name, sha in frozen['weight_hashes'].items():
        if digest(exp.OLD / name) != sha:
            raise ValueError(f'Changed option values in {name}')
    selected = frozen['selected']
    spec = dict(mode=selected['mode'], threshold=selected['threshold'], weight_hashes=frozen['weight_hashes'],
                panel_sha256=digest(OUT / 'panels.json'))
    lock_path = OUT / 'gate_control.json'
    if lock_path.exists() and exp.load(lock_path) != spec:
        raise ValueError('Frozen gate control changed')
    exp.save(lock_path, spec)
    exp.evaluate(pool, panel, 'confirm', 'gate', spec['mode'], spec['threshold'])


def flow_replays(pool, arm, panel, model_name='learned'):
    # Select the first 128 registered routes without reference to any outcomes.
    panel = panel[:128]
    rows = {}
    for kind in ('rule', model_name):
        for flow in ('weak', 'jump'):
            path = OUT / 'confirm' / f'flow_{kind}_{flow}.json'
            cases = [dict(r, flow=flow) for r in panel]
            if path.exists():
                runs = exp.load(path)
            else:
                mode, weights = ('rule', None) if kind == 'rule' else (arm['mode'], arm['weights'])
                jobs = [(r['index'], 'test', mode, weights) for r in panel]
                runs = list(pool.map(partial(exp.episode, flow_override=flow), jobs))
                exp.save(path, runs)
            if any(any(a[k] != b[k] for k in exp.ID) for a, b in zip(cases, runs, strict=True)):
                raise ValueError('Flow diagnostic route mismatch')
            rows[kind, flow] = runs
    return rows


def compare(base, rows):
    m = exp.metrics(base, rows)
    common = [b['actual_s'] - a['actual_s'] for a, b in zip(base, rows)
              if a['ending'] == b['ending'] == 'success']
    n0 = sum(r['ending'] == 'success' for r in base)
    discordant = m['rescues'] + m['losses']
    p = binomtest(m['rescues'], discordant, .5).pvalue if discordant else 1.
    return dict(**m, n=len(rows), baseline_safe=n0,
                retention=(n0 - m['losses']) / n0 if n0 else None,
                rescue_by_ending=dict(Counter(a['ending'] for a, b in zip(base, rows)
                                              if a['ending'] != 'success' and b['ending'] == 'success')),
                loss_by_ending=dict(Counter(b['ending'] for a, b in zip(base, rows)
                                            if a['ending'] == 'success' and b['ending'] != 'success')),
                paired_p=p, common_success=len(common), common_time_delta_s=float(np.mean(common)) if common else None,
                cpu_ms_per_decision=sum(r['cpu_ms'] for r in rows) / sum(r['decisions'] for r in rows))


def case_plot(lock, flow_data, rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    arm = lock['learned']
    examples = []
    for weak, jump, learned in zip(flow_data['rule', 'weak'], flow_data['rule', 'jump'],
                                   flow_data['learned', 'jump'], strict=True):
        if weak['ending'] == learned['ending'] == 'success' and jump['ending'] != 'success':
            examples.append(('同一路线改变血流', [('弱流规则', weak, False), ('阶跃规则', jump, False),
                                                   ('阶跃学习转向', learned, True)]))
            break
    for rule, learned in zip(rows['rule'], rows['learned'], strict=True):
        if rule['ending'] == 'success' and learned['ending'] != 'success':
            examples.append(('原成功路线的损失', [('原规则', rule, False), ('学习转向', learned, True)]))
            break
    if not examples:
        return []
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    fig, axes = plt.subplots(1, len(examples), figsize=(5.7 * len(examples), 3.9), squeeze=False,
                             layout='constrained')
    info = []
    endings = dict(success='到靶', collision='碰撞', timeout='超时', lost='出界')
    for ax, (title, trials) in zip(axes[0], examples):
        event = []
        for j, (label, record, use_policy) in enumerate(trials):
            idx = record['index']
            row, team, _ = exp.nav.random_route(idx, 'test')
            i = int(team[-1])
            times, distance = [0.], [row['length_mm'][i]]

            def track(env, _, geo, velocity):
                times.append(env.elapsed_s)
                distance.append(geo[i])

            controller = exp.Steering(arm['weights']) if use_policy else None
            result, _, _ = exp.nav.episode(row, record['flow'], team, 'rule', 12, None, exp.nav.SEED + idx,
                                           image_guidance='forks', active_speed_mm_s=1.5, first_contact_ends=True,
                                           candidate_transform=controller.transform if controller else None, on_physics=track)
            if result['ending'] != record['ending'] or not np.isclose(result['elapsed_s'], record['actual_s']):
                raise ValueError('Example trajectory disagrees with its frozen replay')
            color = '#116d70' if use_policy else ('#b65135' if record['ending'] != 'success' else '#556b87')
            line, = ax.plot(times, distance, lw=1.8, ls='--' if j == 0 else '-', color=color,
                            label=f"{label} · {endings[result['ending']]} {times[-1]:.1f} s")
            ax.plot(times[-1], distance[-1], 'o' if result['ending'] == 'success' else 'X', color=line.get_color())
            event.append(dict(policy=label, ending=result['ending'], elapsed_s=times[-1]))
        if trials[1][1]['flow'] == 'jump':
            ax.axvline(3., lw=1., color='#aaa', ls=':', label='血流阶跃时刻')
        ax.set(xlabel='物理时间 (s)', ylabel='沿血管到靶点剩余距离 (mm)', title=f"{title} · 路线 {idx}")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        info.append(dict(case=title, index=idx, events=event))
    fig.savefig(OUT / 'route_replays.png', dpi=170)
    plt.close(fig)
    return info


def report(lock, panel, flow_data, replication_flow=None):
    names = ['rule', 'fixed', 'gate', 'learned', 'other_seed']
    names.extend(k for k in ('initial', 'early') if lock['fixed']['name'] != k)
    rows = {k: exp.load(OUT / 'confirm' / f'{k}.json') for k in names}
    for data in rows.values():
        if any(any(r[k] != p[k] for k in exp.ID) for r, p in zip(data, panel, strict=True)):
            raise ValueError('Unmatched confirmation panel')
    res = {k: compare(rows['rule'], v) for k, v in rows.items()}
    pair = {k: compare(v, rows['learned']) for k, v in rows.items() if k != 'learned'}
    # Two predeclared primary comparisons, using exact paired tests and Holm correction.
    ranked = sorted(('rule', 'fixed'), key=lambda k: pair[k]['paired_p'])
    first, second = ranked
    adjusted = {first: min(1., 2 * pair[first]['paired_p'])}
    adjusted[second] = max(adjusted[first], pair[second]['paired_p'])
    by_flow = {}
    for kind in FLOW:
        groups = [[r for r in rows[k] if r['flow'] == kind] for k in ('rule', 'learned')]
        by_flow[kind] = compare(*groups)
    flow_stats = {f: compare(flow_data['rule', f], flow_data['learned', f]) for f in ('weak', 'jump')}
    flips = {}
    for k in ('rule', 'learned'):
        a, b = flow_data[k, 'weak'], flow_data[k, 'jump']
        flips[k] = dict(failed_only_after_jump=sum(x['ending'] == 'success' and y['ending'] != 'success'
                                                    for x, y in zip(a, b)),
                        succeeded_only_after_jump=sum(x['ending'] != 'success' and y['ending'] == 'success'
                                                      for x, y in zip(a, b)))
        for f in ('weak', 'jump'):
            nominal = {r['index']: r for r in rows[k] if r['flow'] == f}
            for r in flow_data[k, f]:
                old = nominal.get(r['index'])
                if old and any(r[t] != old[t] for t in ('ending', 'changes', 'time_s')):
                    raise ValueError('Same-profile replay was not deterministic')
    exp.save(OUT / 'summary.json', dict(versus_rule=res, learned_versus=pair, holm=adjusted,
                                        flow_groups=by_flow, flow_perturbation=flow_stats, flow_flips=flips))
    with (OUT / 'paired_routes.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([*exp.ID, *names])
        for i, r in enumerate(panel):
            writer.writerow([*(r[k] for k in exp.ID), *(rows[k][i]['ending'] for k in names)])

    m = res['learned']
    fixed = pair['fixed']
    n = len(panel)
    doc = ['# 稀疏分叉标记下的双目血管导航', '',
           f"在 {n} 条确认路线中，原视觉规则安全到靶 {m['baseline_safe']} 条，回报优化转向安全到靶 {m['safe']} 条。"
           f"新策略救回 {m['rescues']} 条，丢失 {m['losses']} 条，原成功路线保留率 {m['retention']:.1%}。"
           f"相对验证选出的固定控制器，救回 {fixed['rescues']} 条，丢失 {fixed['losses']} 条。", '',
           '## 配对确认', '',
           '| 策略 | 安全到靶 | 碰撞 | 超时 | 出界 | 救回 / 丢失¹ | 平均计分时间 (s) | 每次局部决策 CPU 时间 (ms) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, r in res.items():
        doc.append(f"| {LABEL[k]} | {r['safe']}/{n} | {r['collision']} | {r['timeout']} | {r['lost']} | "
                   f"{r['rescues']} / {r['losses']} | {r['mean_scored_s']:.2f} | {r['cpu_ms_per_decision']:.3f} |")
    doc += ['', '¹ 救回和丢失均逐路线对原规则计算。失败按该路线的截止时间计分，成功取实际到达时间。'
            '局部决策 CPU 时间从可用的观测和分割图开始，覆盖转向计算与选动作；相机成像、分割、仿真物理和底层伺服另计。', '',
            '## 学习贡献', '',
            f"固定对照取验证分数最高的 `{lock['fixed']['name']}`。主策略为 `{lock['learned']['name']}`。"
            '两项主比较使用双侧精确 McNemar 检验，并以 Holm 法校正。', '',
            '| 回报优化转向对照 | 救回 | 丢失 | 成功率差（百分点）| 配对 p | Holm 校正 p | 共同成功路线数 | 共同成功到达时间差 (s) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, r in pair.items():
        adj = f"{adjusted[k]:.4g}" if k in adjusted else '探索性'
        doc.append(f"| {LABEL[k]} | {r['rescues']} | {r['losses']} | {(r['rescues']-r['losses'])*100/n:+.2f} | "
                   f"{r['paired_p']:.4g} | {adj} | {r['common_success']} | {r['common_time_delta_s']:+.2f} |")
    doc += ['', '## 血流条件', '', '| 确认集工况 | 路线数 | 原规则成功 | 学习转向成功 | 救回 | 丢失 |',
            '|---|---:|---:|---:|---:|---:|']
    for k, r in by_flow.items():
        doc.append(f"| {FLOW[k]} | {r['n']} | {r['baseline_safe']} | {r['safe']} | {r['rescues']} | {r['losses']} |")
    doc += ['', '不同工况的主表含不同路线。为检验改变血流的影响，另取确认清单前 128 条，固定起终点、解剖、'
            '场景种子和控制器，分别重放持续弱流和第 3 秒升至 8 倍的阶跃流。', '',
            '| 同一批 128 条路线 | 原规则成功 | 学习转向成功 | 救回 | 丢失 |', '|---|---:|---:|---:|---:|']
    for f, r in flow_stats.items():
        doc.append(f"| {FLOW[f]} | {r['baseline_safe']} | {r['safe']} | {r['rescues']} | {r['losses']} |")
    for k in flips:
        doc += ['', f"{LABEL[k]}由弱流切换为阶跃流后，{flips[k]['failed_only_after_jump']} 条由成功转为失败，"
                f"{flips[k]['succeeded_only_after_jump']} 条由失败转为成功。"]
    jump_failures = [i for i, (w, j) in enumerate(zip(flow_data['rule', 'weak'], flow_data['rule', 'jump']))
                     if w['ending'] == 'success' and j['ending'] != 'success']
    recovered = sum(flow_data['learned', 'jump'][i]['ending'] == 'success' for i in jump_failures)
    doc += ['', f'原规则仅在阶跃后失败的 {len(jump_failures)} 条中，主学习策略在阶跃流下救回 {recovered} 条。'
            '这组干预只检验该弱流到阶跃流的变化，实际系统还需要验证相机误差、标记配准与驱动响应。']
    doc += ['', '## 方法与适用范围', '',
            '- 执行时的路线信息是投影图上的稀疏分叉及终点标记。原规则和候选策略共用带噪双目帧、同一伺服、0.5 s 名义决策周期和 1.50 mm/s 驱动上限。训练和计分使用仿真终止信息。首次接触即判失败。',
            '- 原规则从 12 个预置位移中选择一步。视觉恢复可根据两幅图的投影净空在 166 个方向中选择短程参考点。回报优化转向在这个动作接口上搜索 7 个参数，控制何时接管、朝向目标的权重、近远处净空、速度方向、漂移补偿和步长。每个决策周期重新选方向。',
            '- 两个随机种子各做 3 代交叉熵策略搜索。每代 9 组参数在同一批 36 条训练路线上比较，从 512 条训练配置中抽样，共 1944 次策略回合。按救回数减去 1.5 倍丢失数排序，平分优先丢失少、平均计分时间短的候选。各代冠军进入 192 条验证路线。蒙特卡洛接管对照复用该验证集冻结的最优接管阈值。',
            '- 768 条确认路线先于确认评估注册，同一解剖下的起终点组合在训练、验证与本次确认之间互斥。两种学习方法都依赖手工定义的光学方向和底层伺服。数据来自已知仿真解剖模板和已配准的稀疏标记。',
            '', '[参数与训练设置](protocol.json) · [固定路线清单](panels.json) · [验证选择和冻结权重](selection.json) · [逐路线结局](paired_routes.csv) · [完整统计](summary.json)']
    train_indices = {r['index'] for path in (OUT / 'train').glob('*_p*.json') for r in exp.load(path)}
    doc += ['', f'两次策略搜索实际用到 {len(train_indices)} 个不同训练场景，确认集覆盖 {len({r["anatomy"] for r in panel})} 种解剖模板。'
            '另一个种子也按自身验证分数选取后冻结，两个种子共用训练场景池和确认清单。']
    examples = case_plot(lock, flow_data, rows)
    if examples:
        exp.save(OUT / 'replay_cases.json', examples)
        doc += ['', '## 路线重放', '',
                '按清单顺序取首条符合条件的路线，重放结局和终止时间均与确认记录一致。图中的剩余距离来自仿真计分端。',
                '', '![同路线的血流对照与原成功路线的损失](route_replays.png)']
    replication = OUT / 'replication/summary.json'
    if replication.exists():
        rep = exp.load(replication)
        primary, secondary = rep['learned_vs_fixed'], rep['learned_vs_rule']
        doc += ['', '## 第二批独立路线复测', '',
                f"第一批确认中另一个种子 9041 达到 {res['other_seed']['safe']}/{n}。随后冻结其权重，在第二批 {primary['n']} 条新路线复测。"
                f"原规则、固定转向和种子 9041 的安全到靶数分别为 {secondary['baseline_safe']}、{primary['baseline_safe']}、{primary['safe']}。"
                f"学习转向相对固定转向救回 {primary['rescues']} 条、丢失 {primary['losses']} 条，双侧配对 p 值为 {primary['paired_p']:.4g}。"
                ' [第二批协议和报告](replication/REPORT.md)']
        if replication_flow:
            scores = {f: compare(replication_flow['rule', f], replication_flow['replica', f])
                      for f in ('weak', 'jump')}
            restored = sum(replication_flow['replica', 'jump'][i]['ending'] == 'success' for i in jump_failures)
            exp.save(OUT / 'replication/flow_diagnostic.json',
                     dict(same_128_routes=scores, rule_failures_only_after_flow_jump=len(jump_failures),
                          rescued_under_flow_jump=restored))
            doc += ['', f"在第一批前 128 条固定路线的血流干预上，种子 9041 在持续弱流和阶跃流下分别成功 "
                    f"{scores['weak']['safe']} 和 {scores['jump']['safe']} 条。原规则遇阶跃后新增的 {len(jump_failures)} 条失败中，该种子救回 {restored} 条。"
                    ' [同路线血流干预明细](replication/flow_diagnostic.json)']
    (OUT / 'REPORT.md').write_text('\n'.join(doc) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('gate', 'flow', 'report'), required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    panel = exp.load(OUT / 'panels.json')['confirm']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.phase == 'gate':
            gate_control(pool, panel)
        else:
            lock = exp.load(OUT / 'selection.json')
            if lock['panel_sha256'] != digest(OUT / 'panels.json') or lock['script_sha256'] != digest(Path(exp.__file__)):
                raise ValueError('Frozen model or panel mismatch')
            data = flow_replays(pool, lock['learned'], panel)
            if args.phase == 'report':
                replication_file = OUT / 'replication/summary.json'
                replica = None
                if replication_file.exists():
                    arm = exp.load(OUT / 'replication/protocol.json')['candidate']
                    replica = flow_replays(pool, arm, panel, model_name='replica')
                report(lock, panel, data, replica)
