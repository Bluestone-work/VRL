"""Audit frozen option selection and export paired RL results."""
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_option_ddqn as run
from scripts.v3.report_camera_residual import paired

sim, exp, OUT = run.sim, run.exp, run.OUT
ARMS = ('parent', 'passage', 'fixed', 'learned')
LABEL = dict(parent='上轮主模型 model_3', passage='前进回报 CNN', fixed='固定切换规则', learned='Double DQN')


def contrasts(data):
    pairs = {key: paired(data[key], data['learned']) for key in ARMS[:-1]}
    adj = 0.
    for j, key in enumerate(sorted(pairs, key=lambda k:pairs[k]['mcnemar_p'])):
        adj = max(adj, min(1., (len(pairs) - j) * pairs[key]['mcnemar_p']))
        pairs[key]['holm_p'] = adj
    return pairs


def verify(panel, lock):
    protocol = exp.load(OUT / 'protocol.json')
    model = OUT / (lock['selected'].rsplit('_m', 1)[0] + '.pt')
    assert sim.cam.digest(OUT / 'protocol.json') == lock['protocol']
    assert sim.cam.digest(model) == lock['sha256']
    assert sim.cam.digest(OUT / 'cohorts.json') == protocol['panel_sha']
    for f in (run.__file__, sim.__file__, sim.cam.__file__, sim.PARENT, sim.PASSAGE):
        assert sim.cam.digest(f) == protocol['sources'][Path(f).name]
    assert lock['selected'] == max(lock['validation'], key=lambda k:exp.ranking(lock['validation'][k]))
    def read_stage(stage, names):
        return {k:run.checked(exp.load(OUT / stage / (v+'.json')), panel[stage]) for k,v in names.items()}
    val = read_stage('validation', {k:lock['selected'] if k=='learned' else k for k in ARMS})
    assert exp.metrics(val['parent'],val['learned']) == lock['validation'][lock['selected']]
    test = read_stage('test', {k:k for k in ARMS})
    return val, test, model


def write():
    panel, lock = (exp.load(OUT / file) for file in ('cohorts.json', 'selection.json'))
    val, test, model = verify(panel, lock)
    replay_files = list(OUT.glob('replay_*.npz'))
    done, transitions = 0, 0
    actions = np.zeros(4, dtype=int)
    for f in replay_files:
        with np.load(f) as d:
            assert len({len(d[k]) for k in d}) == 1
            assert all(np.isfinite(d[k]).all() for k in d)
            actions += np.bincount(d['a'], minlength=4)
            done += (d['discount']==0).sum()
            transitions += len(d['a'])
            assert int((d['discount']==0).sum()) == len(exp.load(f.with_suffix('.json')))
    assert done == len(panel['train'])
    stats = contrasts(test)
    timings = {}
    for k in ARMS[:-1]:
        rows = [(r['actual_s'],s['actual_s']) for r,s in zip(test[k],test['learned'], strict=True)
                if r['ending']==s['ending']=='success']
        timings[k] = dict(common=len(rows), mean_before_s=float(np.mean([a for a,_ in rows])),
                          mean_rl_s=float(np.mean([b for _,b in rows])))
    disposition = all(s['ci95_pp'][0]>0 and s['holm_p']<.05 for s in stats.values())
    diagnosis = {k:run.checked(exp.load(OUT / 'diagnosis' / (k+'.json')), panel['train'][:192])
                 for k in ('parent','passage')}
    diag_pairs = paired(diagnosis['parent'], diagnosis['passage'])
    tail = {}
    for k,rows in diagnosis.items():
        tail[k] = {}
        for ending in sorted({r['ending'] for r in rows}):
            group = [r for r in rows if r['ending']==ending]
            tail[k][ending] = dict(n=len(group), **{f:float(np.mean([r['last10'][f] for r in group]))
                                                    for f in group[0]['last10']})
    use = dict(counts=np.sum([r['option_counts'] for r in test['learned']],axis=0).tolist(),
               routes_switched=sum(r['switches']>0 for r in test['learned']))
    groups = {}
    for flow in sorted({r['flow'] for r in test['parent']}):
        groups[flow] = paired(*[[r for r in test[k] if r['flow']==flow] for k in ('parent','learned')])
    endings = {k:dict(Counter(r['ending'] for r in v)) for k,v in test.items()}
    switch_pairs = {k:dict(Counter(a['ending']+' -> '+b['ending'] for a,b in zip(test[k],test['learned'])))
                    for k in ARMS[:-1]}
    exp.save(OUT / 'summary.json',dict(test=stats, endings=endings, common_arrival_s=timings, selection=lock,
             adopt=disposition, option_use=use, transition_counts=actions.tolist(), total_transitions=transitions,
             validation={k:exp.metrics(val['parent'],v) for k,v in val.items()}, ending_changes=switch_pairs,
             by_flow=groups, training_diagnosis=dict(pairs=diag_pairs, tail=tail)))
    with (OUT / 'paired_cases.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow([*exp.ID,*[f'{k}_{field}' for k in ARMS for field in ('ending','actual_s')],
                         *['rl_'+k+'_decisions' for k in sim.NAMES], 'rl_switches'])
        for i,r in enumerate(test['learned']):
            writer.writerow([*(r[k] for k in exp.ID),
                *(test[k][i][field] for k in ARMS for field in ('ending','actual_s')),
                *r['option_counts'],r['switches']])
    n=len(panel['test'])
    m=stats['parent']
    dg=tail['passage']
    report=['# 血管导航中的选项级 Double DQN','',
            f"在 {n} 条全新仿真路线上，model_3 有 {m['before']} 条安全到靶，Double DQN 有 {m['safe']} 条。"
            f"配对差为 {m['pp']:+.2f} 个百分点，95% 区间为 {m['ci95_pp'][0]:+.2f} 至 {m['ci95_pp'][1]:+.2f}。"
            + ('本轮达到预设替换标准。' if disposition else '按预先登记的替换标准，继续保留 model_3 为主模型。'),'',
            '| 同一批 768 条路线 | 安全到靶 | 碰撞 | 超时 | 出界 | 对 model_3 救回 / 丢失 |',
            '|---|---:|---:|---:|---:|---:|']
    for k in ARMS:
        s=exp.metrics(test['parent'],test[k])
        report.append(f"| {LABEL[k]} | {s['safe']}（{s['safe']*100/n:.2f}%）| {s['collision']} | {s['timeout']} | {s['lost']} | {s['rescues']} / {s['losses']} |")
    report+=['','## RL 选择动作的独立贡献','',
             '| Double DQN 对照 | 净差（百分点） | 95% 配对区间 | 救回 / 丢失 | 原成功路线保留 | 精确 McNemar p | Holm p | 共同到靶的平均时间差（秒） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,m in stats.items():
        lo,hi=m['ci95_pp']
        report.append(f"| {LABEL[k]} | {m['pp']:+.2f} | {lo:+.2f} 至 {hi:+.2f} | {m['rescues']} / {m['losses']} | {m['retained']}/{m['before']} | {m['mcnemar_p']:.4g} | {m['holm_p']:.4g} | {m['common_time_change_s']:+.2f} |")
    report+=['',f"Double DQN 相对固定切换规则的差异衡量在相同候选动作下，学习选择动作的增量。"
             f"其余两项比较衡量整套新策略相对两种冻结 CNN 的变化。配对 95% 区间按路线重采样 50,000 次，各区间为单项区间。"
             "三项双侧精确 McNemar 检验统一做 Holm 校正。三项比较的区间下限均大于零且校正 p 均小于 0.05 时采用新策略。"
             "预登记的大幅提高目标为相对主模型净增 10 个百分点。",'',
             '## 策略怎样学','',
             '两个冻结的双目 CNN 分别提供前进回报模型与原主模型的参考位移。另外两个选项沿可见通道避让或加强向当前标记推进。'
             '固定切换规则用投影间隙和连续停滞次数选择同样四个选项。Double DQN 接收 40 个来自当前相机、近期进展和控制指令的数值，包括各候选位移的投影间隙。'
             '包含状态价值头和动作优势头的小型神经网络估计四个选项的长期回报；在线网络选下个动作，独立的目标网络计算其价值，训练从经验回放中采样。'
             '每四次参考更新重新选择，稀疏目标标记变更可提前触发。每次参考更新仍读取新图像，沿用 0.5 秒名义决策间隔、1.50 mm/s 驱动上限及首次接触终止。','',
             f"训练覆盖 1,280 条去重路线，分两轮收集 {transitions:,} 次真实仿真选项转移，每种动作各为 {actions.tolist()} 次。"
             "奖励包含沿管路接近靶点、耗时、近壁暴露及完整回合结局。成功 +12，碰撞或出界 −14，超时 −10。"
             "折扣随实际选项持续时间计算，终止后不再引入下一状态价值。训练端使用真实几何计算奖励，执行端只接收相机及控制信息。"
             "策略未输入路线编号、解剖标签、真实血流、精确中心线或按路线长度设定的截止时间。",'',
             f"在 256 条验证路线比较两轮权重及两个切换阈值。按救回数减 1.5 倍丢失数选定 {lock['selected']}，验证到靶数为 "
             f"{sum(r['ending']=='success' for r in val['parent'])} → {sum(r['ending']=='success' for r in val['learned'])}。"
             f"冻结后在新测试集上，每种选项实际占用参考更新 {use['counts']} 次，{use['routes_switched']}/{n} 条路线发生过切换。",'',
             '## 下游结局与停滞诊断','',
             f"另在训练划分的前 192 条路线上配对重放两个 CNN。使用前进回报 CNN 后救回 {diag_pairs['rescues']} 条、丢失 {diag_pairs['losses']} 条。"]
    if 'success' in dg and 'timeout' in dg:
        report.append(f"该 CNN 超时的 {dg['timeout']['n']} 条路线中，最后至多十次参考更新有 {100*dg['timeout']['stalled']:.1f}% 处于至少连续两次低推进状态；"
                      f"成功的 {dg['success']['n']} 条路线相应比例为 {100*dg['success']['stalled']:.1f}%。先逐条路线计算，再取组内平均。")
    report+=['','| 血流工况 | 路线数 | 上轮到靶 | RL 到靶 | 救回 / 丢失 |',
             '|---|---:|---:|---:|---:|']
    for flow,s in groups.items():
        report.append(f"| {flow} | {s['n']} | {s['before']} | {s['safe']} | {s['rescues']} / {s['losses']} |")
    report+=['','分工况结果用于描述。只运行一组新网络训练种子，全部路线来自同一仿真系统的九种既有解剖模板。'
                '训练、验证、测试按解剖与起终点组合、场景种子双重去重，新面板排除了登记的历史评估路线。到达时间仅在双方均成功的配对路线上统计。','',
             f'[训练与计分协议](protocol.json) · [验证选择](selection.json) · [冻结 Q 网络]({model.name}) · [逐路线结局与到达时间](paired_cases.csv) · [统计明细](summary.json)']
    (OUT / 'REPORT.md').write_text('\n'.join(report)+'\n')


if __name__ == '__main__':
    write()
