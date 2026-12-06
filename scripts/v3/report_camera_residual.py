"""Audit paired training ablations and export the frozen camera navigation results."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_residual as run

cam, exp, OUT = run.cam, run.cam.prev, run.OUT


def paired(control, study):
    m = exp.metrics(control, study)
    wins, losses, n = m['rescues'], m['losses'], len(control)
    before = sum(r['ending']=='success' for r in control)
    probs = np.array([wins, losses, n-wins-losses]) / n
    boot = np.random.default_rng(12577).multinomial(n, probs, 50000)
    ci = np.quantile((boot[:,0] - boot[:,1])*100/n, [.025,.975])
    common = [b['actual_s'] - a['actual_s'] for a,b in zip(control,study)
              if a['ending'] == b['ending'] == 'success']
    return dict(**m, before=before, n=n, pp=(wins-losses)*100/n, ci95_pp=ci.tolist(),
                retained=before-losses, retention_pct=100*(before-losses)/before if before else None,
                mcnemar_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.,
                common_time_change_s=float(np.mean(common)) if common else None,
                rescued_endings=dict(Counter(a['ending'] for a,b in zip(control,study)
                                             if a['ending']!='success' and b['ending']=='success')))


def percentage(r):
    return f"{r['safe']}/{r['n']}（{100*r['safe']/r['n']:.1f}%）"


def figure(records, labels, contrasts):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    fig, ax=plt.subplots(figsize=(8.6,4.1),layout='constrained')
    for i, (a,b) in enumerate(contrasts):
        r = records[f'{a}/{b}']
        lo,hi=r['ci95_pp']
        ax.plot([lo,hi],[i,i],color='#326f78',lw=2)
        ax.scatter(r['pp'],i,c='#13525d',s=38,zorder=3)
        ax.annotate(f"{r['pp']:+.1f}",(hi,i),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
    ax.axvline(0.,ls='-',color='#888',lw=1)
    ax.axvline(10.,ls='--',color='#a85c36',lw=1,label='本轮 10 个百分点目标')
    ax.set_yticks(range(len(contrasts)),[f'{labels[b]} 对 {labels[a]}' for a,b in contrasts])
    ax.invert_yaxis()
    ax.set_xlabel('安全到靶率配对差（百分点），横线为 95% 路线重采样区间')
    ax.set_title('同一批血管路线上的学习增益')
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.margins(x=.15,y=.17)
    ax.spines[['right','top']].set_visible(False)
    fig.savefig(OUT/'learning_gain.png',dpi=165)
    plt.close(fig)


def main():
    panel = exp.load(OUT/'cohorts.json')
    lock = exp.load(OUT/'selection.json')
    primary = lock['primary']
    for name, sha in lock['hashes'].items():
        if cam.digest(OUT/(name+'.pt')) != sha:
            raise ValueError('Frozen checkpoint changed')
    if lock['cohorts'] != cam.digest(OUT/'cohorts.json'):
        raise ValueError('Frozen panel changed')
    labels = dict(fixed='固定参数转向',prior='上轮 9041',dagger='示范与 DAgger',reward_6='仅奖励 PPO',
                  model_3='短时模型回报')
    labels[primary]='示范加 PPO'
    rows = {a:exp.load(OUT/'confirmation'/(a+'.json')) for a in labels}
    for data in rows.values():
        if any(any(r[k]!=p[k] for k in exp.ID) for r,p in zip(data,panel['confirmation'],strict=True)):
            raise ValueError('Test route identity mismatch')
    historical = exp.load(exp.OUT/'panels.json')
    old = historical['validation'] + historical['confirm'] + exp.load(exp.OUT/'replication/cases.json')
    checks = {}
    training = []
    for g in ('demo_*.json', 'dagger_*.json','ppo_train_*.json','model_data_*.json','reward_train_*.json'):
        paths=list(OUT.glob(g))
        for path in paths:
            training.extend(exp.load(path))
    for key in (exp.route_key, lambda r:r['scene_seed']):
        val = {key(r) for r in panel['validation']}
        confirm = {key(r) for r in panel['confirmation']}
        assert len(val)==192 and len(confirm)==768 and not (val & confirm)
        assert not ((val | confirm) & {key(r) for r in training + old})
    for j in range(1,run.ROUNDS+1):
        a,b=[exp.load(OUT/f'{prefix}_train_{j}.json') for prefix in ('ppo','reward')]
        assert all(all(r[k]==s[k] for k in exp.ID) for r,s in zip(a,b,strict=True))
    checks['distinct_training_scene_seeds']=len({r['scene_seed'] for r in training})
    checks['confirmation_anatomies']=len({r['anatomy'] for r in panel['confirmation']})
    comps = [('prior',primary),('prior','dagger'),('prior','reward_6'),('prior','model_3'),
             ('dagger',primary),('fixed',primary),('fixed','model_3'),('fixed','reward_6'),('prior','fixed')]
    pairs = {f'{a}/{b}':paired(rows[a],rows[b]) for a,b in comps}
    # Two reward-only mechanisms form the supplementary comparison family.
    keys = sorted(['prior/reward_6','prior/model_3'],key=lambda k:pairs[k]['mcnemar_p'])
    adj = min(1.,2*pairs[keys[0]]['mcnemar_p'])
    pairs[keys[0]]['holm_p']=adj
    pairs[keys[1]]['holm_p']=max(adj,pairs[keys[1]]['mcnemar_p'])
    by_flow={}
    by_anatomy={}
    for group, target in [('flow',by_flow), ('anatomy',by_anatomy)]:
        for g in sorted({r[group] for r in rows['prior']}):
            rr=lambda a:[r for r in rows[a] if r[group]==g]
            target[g]={k:paired(rr('prior'),rr(k)) for k in (primary,'model_3')}
    weights = {k:cam.digest(OUT/(k+'.pt')) for k in labels if k not in ('prior','fixed')}
    exp.save(OUT/'summary.json',dict(primary=primary,paired=pairs,by_flow=by_flow,by_anatomy=by_anatomy,
                                     audits=checks,weights_sha256=weights))
    with (OUT/'paired_cases.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow([*exp.ID,*labels])
        for i,p in enumerate(panel['confirmation']):
            writer.writerow([*(p[k] for k in exp.ID),*(rows[k][i]['ending'] for k in labels)])
    figure(pairs,labels,comps[:5])
    baseline=sum(r['ending']=='success' for r in rows['prior'])
    m=pairs['prior/'+primary]
    incremental=pairs['dagger/'+primary]
    intervals=lambda s:f"{s['ci95_pp'][0]:+.2f} 至 {s['ci95_pp'][1]:+.2f}"
    lines=['# 双目视觉策略的学习增益', '',
           f"预先指定的主比较以原 9041 策略为起点。在 768 条新仿真路线上，零修正时 {baseline} 条安全到靶，"
           f"训练后的 {primary} 达到 {m['safe']} 条，净差 {m['pp']:+.2f} 个百分点，95% 区间为 {intervals(m)}。"
           f"按点估计判定，{'达到' if m['pp']>=10 else '低于'}预设的 10 个百分点目标。", '',
           '| 策略 | 安全到靶 | 碰撞 | 超时 | 出界 | 相对 9041 救回 / 丢失 |',
           '|---|---:|---:|---:|---:|---:|']
    for k in ('fixed','prior','reward_6','model_3','dagger',primary):
        r=paired(rows['prior'],rows[k])
        lines.append(f"| {labels[k]} | {percentage(r)} | {r['collision']} | {r['timeout']} | {r['lost']} | {r['rescues']} / {r['losses']} |")
    lines+=['','## 学习步骤与独立贡献','','| 对比 | 净增（百分点） | 配对 95% 区间 | 救回 / 丢失 | 精确配对 p |',
            '|---|---:|---:|---:|---:|']
    for a,b in comps[:-1]:
        r=pairs[f'{a}/{b}']
        lines.append(f"| {labels[b]} 对 {labels[a]} | {r['pp']:+.2f} | {intervals(r)} | {r['rescues']} / {r['losses']} | {r['mcnemar_p']:.3g} |")
    lines+=['',f"混合训练的 PPO 阶段以 DAgger 权重开始，额外贡献 {incremental['pp']:+.2f} 个百分点。"
            '该阶段仍使用少量示范正则项，增量衡量整个微调步骤。'
            f"两项无专家动作示范的补充对照经 Holm 校正后，普通 PPO 的 p 值为 {pairs['prior/reward_6']['holm_p']:.3g}，"
            f"短时模型回报的 p 值为 {pairs['prior/model_3']['holm_p']:.3g}。", '',
            '![同路线配对效应](learning_gain.png)', '',
            '## 方法与边界','',
            '- 所有正式确认均使用相同的场景、驱动上限 1.50 mm/s、0.5 秒名义决策间隔、碰撞终止条件和底层伺服。'
            '网络从两张局部管腔分割图、稀疏目标方向与距离、相机速度、测量状态、指令历史摘要、可见粒子和原策略参考位移预测三维修正。'
            '实验另在 20 条验证路线核对零输出网络，所有逐路线记录与 9041 完全一致。',
            '- 示范预训练覆盖 1248 个训练场景。仿真中心线仅用于产生训练标签。DAgger 在另外 384 个学生自己导航的场景补充教师动作；'
            '随后用 768 个新训练场景做 6 轮 PPO。按 192 条验证路线的救回数减去 1.5 倍损失选择第 6 轮作为主策略。',
            '- 无专家动作对照分别使用两种训练方式。普通 PPO 从零修正开始，与混合 PPO 使用相同的 768 个训练场景、探索噪声和奖励。'
            '短时模型回报也从零修正开始，用 1536 个训练场景，训练时用真实局部管段、血流和粒子位置，在可微的近似运动模型中估算 0.5 秒内的推进与近壁代价。'
            '执行时使用相同的相机网络。这种训练需要仿真几何，优化的是短时代理回报。两个方法的训练数据量与训练信号不同。',
            '- 场景覆盖 9 种既有解剖模板。按解剖及起终点组合和场景种子核验训练、验证、确认互斥。'
            '置信区间由 50,000 次配对路线重采样计算，条件于当前模板及仿真设置。仅运行一组新网络训练随机种子。',
            '', '## 不同血流下的结果', '', '| 工况 | 路线数 | 9041 到靶 | 示范加 PPO 到靶 | 短时模型回报到靶 |',
            '|---|---:|---:|---:|---:|']
    cn={'weak':'弱流','strong':'强流','jump':'阶跃流','pulse':'脉动流'}
    for k,v in by_flow.items():
        r=v[primary];lines.append(f"| {cn[k]} | {r['n']} | {r['before']} | {r['safe']} | {v['model_3']['safe']} |")
    flow_path = OUT/'same_route_flow/summary.json'
    if flow_path.exists():
        flow = exp.load(flow_path)
        weak, jump = [flow['each_flow'][k] for k in ('weak','jump')]
        lines += ['',f"另取本批清单前 {flow['routes']} 条，在同一起终点、解剖和场景种子下改变流况。"
                  f"持续弱流下，9041 与短时模型回报分别到靶 {weak['before']} 和 {weak['safe']} 条；"
                  f"第 3 秒将弱流升至 8 倍时，两者分别到靶 {jump['before']} 和 {jump['safe']} 条。"
                  f"原策略在弱流能够到达、在阶跃流失败的 {flow['failed_only_after_jump']} 条路线中，新策略救回 {flow['rescued_after_jump']} 条。"
                  ' [配对血流干预记录](same_route_flow/summary.json)']
    rep_path = OUT/'replication/summary.json'
    if rep_path.exists():
        rep = exp.load(rep_path)
        cases = exp.load(OUT/'replication/cases.json')
        arms = exp.load(OUT/'replication/protocol.json')['weights']
        if any(cam.digest(OUT/(k+'.pt'))!=sha for k,sha in arms.items()):
            raise ValueError('Replication weights changed')
        for key in (exp.route_key, lambda x:x['scene_seed']):
            new = {key(r) for r in cases}
            if len(new)!=768 or new.intersection(key(r) for r in training+old+panel['validation']+panel['confirmation']):
                raise ValueError('Replication identities overlap')
        lines += ['', '## 冻结权重后的独立复测','',
                  '按首批确认结果固定两个点估计超过 10 个百分点的网络，再生成第二批 768 条新路线。两个对照分别与同一批 9041 结果配对。', '',
                  '| 策略 | 9041 到靶 | 学习后到靶 | 救回 / 丢失 | 净增（百分点） | 95% 配对区间 | Holm 校正 p |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for k in ('model_3',primary):
            r=rep[k]
            lines.append(f"| {labels[k]} | {r['before']} | {r['safe']} | {r['rescues']} / {r['losses']} | "
                         f"{r['pp']:+.2f} | {intervals(r)} | {r['holm_p']:.3g} |")
        lines += ['', '[复测前锁定的模型](replication/protocol.json) · [复测路线清单](replication/cases.json) · '
                  '[复测统计](replication/summary.json)']
    lines+=['','[冻结协议](protocol.json) · [验证选择](selection.json) · [完整统计](summary.json) · [逐路线结局](paired_cases.csv) · '
            '[示范加 PPO 权重]('+primary+'.pt) · [模型回报权重](model_3.pt)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('primary',m,flush=True)


if __name__=='__main__':
    main()
