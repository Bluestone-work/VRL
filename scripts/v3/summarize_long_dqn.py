"""Audit paired panels and write tables and a four-metric figure for the long DQN."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.v3.long_centerline_dqn import LONG, SHORT, SEEDS, CHECKPOINTS, score
from marl.v3.centerline_actions import ACTION_NAMES,NAVIGATION_ACTION_IDS

LABELS={'dqn':'长训 DQN（验证选轮）','final':'长训 DQN（第 20 轮）','short':'短训 DQN（第 4 轮）',
        'ippo':'原版 IPPO','pursuit':'Pursuit','adaptive_pursuit':'自适应 Pursuit',
        'pac_nmpc':'PAC-NMPC','rule':'12 动作规则'}
BASE=['short','ippo','pursuit','adaptive_pursuit','pac_nmpc','rule']
METRICS=['safe_success','success','T_last_deadline_scored_s','conflict','wall_contact_robot_s',
         'lost_any','obstacle_collision_events','obstacle_contact_robot_s','spacing_violation_pair_s','target_coverage']


def records(path):
    return list(map(json.loads,path.read_text().splitlines()))


def subset(rows,**match):
    return [r for r in rows if all(r[k]==v for k,v in match.items())]


def dump(name,rows):
    with (LONG/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    selected={int(s):e for s,e in json.loads((LONG/'selected.json').read_text()).items()}
    split=json.loads((SHORT/'scenarios.json').read_text())
    test=records(LONG/'test.jsonl')
    validation=records(LONG/'validation.jsonl')
    train=records(LONG/'training.jsonl')
    assert Counter((r['seed'],r['epoch']) for r in train)=={(s,e):8 for s in SEEDS for e in range(1,21)}
    assert {r['task'] for r in train}=={r['base_task_hash'] for r in split['dev']}
    assert all(r['design']=='combined' and tuple(r['action_ids'])==NAVIGATION_ACTION_IDS for r in train)
    for seed in SEEDS:
        assert max(CHECKPOINTS,key=lambda e:score(subset(validation,seed=seed,epoch=e)))==selected[seed]
    methods={m:[] for m in LABELS}
    methods['dqn']=[r for r in test if selected[r['seed']]==r['epoch']]
    methods['final']=subset(test,epoch=20)
    hist=records(SHORT/'test.jsonl')
    methods['short']=subset(hist,design='combined')
    methods['rule']=subset(hist,design='rule')
    baseline=records(LONG/'baselines.jsonl')
    for method in ['ippo','pursuit','adaptive_pursuit','pac_nmpc']:
        methods[method]=subset(baseline,method=method)
    def verify(rows,source,seeds):
        ids={(r['base_task_hash'],r['configuration_hash'],r['suite']) for r in split[source]}
        assert len(rows)==len(seeds)*len(ids)
        for s in seeds:
            assert {(r['task'],r['configuration_hash'],r['suite']) for r in subset(rows,seed=s)}==ids
    for e in CHECKPOINTS:
        verify(subset(validation,epoch=e),'validation',SEEDS)
        verify(subset(test,epoch=e),'test',SEEDS)
    for m,rows in methods.items():
        seeds=SEEDS if m in ('dqn','final','short') else ((41,42,43) if m=='ippo' else (0,))
        if m=='rule':seeds=(0,)
        verify(rows,'test',seeds)
    counts=[]
    def summary(rows):
        return dict(N=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in METRICS})
    for m,rows in methods.items():
        for suite,ss in [('overall',rows),('ordinary',subset(rows,suite='ordinary')),
                         ('crossing',subset(rows,suite='crossing')),('native_n3',subset(rows,n=3))]:
            for s in ['pooled',*sorted({r['seed'] for r in ss})]:
                rr=ss if s=='pooled' else subset(ss,seed=s)
                counts.append(dict(method=m,suite=suite,seed=s,**summary(rr)))
    dump('metrics.csv',counts)
    def table(rows):
        z=summary(rows)
        vals=[f"{sum(r[k] for r in rows)}/{len(rows)}" for k in ('safe_success','success','conflict','lost_any')]
        return f"{vals[0]} | {vals[1]} | {z['T_last_deadline_scored_s']:.1f} | {vals[2]} | {z['wall_contact_robot_s']:.2f} | {vals[3]} | {sum(r['obstacle_collision_events'] for r in rows)}"
    header='| 方法 | 安全成功 | 全靶成功 | 平均末靶时间 s | 间距冲突 | 平均触壁 团·s | 丢团 | 粒子碰撞事件 |'
    bar='|---|---:|---:|---:|---:|---:|---:|---:|'
    lines=['# 12 动作 DQN 长训练与局部导航基线','',
           '长训沿用上轮选出的接触惩罚＋净空预警。共 2 个种子 × 160 个开发回合，每个种子 4,800 次梯度更新。前 32 个回合、960 次更新后，两个网络均与存档短训权重逐张量完全相同，随后保留目标网络、优化器和累积经验回放继续训练。固定同一批 32 个开发任务（16 个普通、16 个交叉），共走五遍，后四遍分别打乱各配置组内顺序。','',
           '验证面板和测试面板各含 15 种解剖，每种各一个普通任务和另一个三团交叉任务。沿用上轮评估面板以进行逐任务对照。高层配置哈希、任务、流场、投放、延迟（1 步）、协调门控、壁面投影和保护器逐任务一致。学习器的多个种子在同一批任务上评估。','',
           '长训预先只允许第 10、20 轮参与选轮。分种子在验证面板上依次优先比较安全成功、全靶成功、少冲突、短末靶时间、少触壁和少粒子接触，平局取较早轮次。第 20 轮的结果也完整保留。','',
           '| 验证种子和轮次 | 安全成功 | 全靶成功 | 平均末靶时间 s | 间距冲突 | 平均触壁 团·s | 丢团 | 粒子碰撞事件 |',bar]
    for s in SEEDS:
        for e in CHECKPOINTS:
            label='（选用）' if selected[s]==e else ''
            lines.append(f'| {s}，第 {e} 轮{label} | '+table(subset(validation,seed=s,epoch=e))+' |')
    lines+=['','## 相同测试任务的总体结果','',header,bar]
    for m in LABELS: lines.append(f'| {LABELS[m]} | '+table(methods[m])+' |')
    lines+=['','安全成功要求全部靶点按期到达、无触壁、无粒子接触或碰撞、无丢团。团间冲突按发生任一真实中心距低于 2 mm 的任务计。末靶时间在任一靶点未完成时记 300 s。DQN 为 2 个种子 × 30 个任务，IPPO 为 3 个种子 × 同 30 个任务，规则方法每任务执行一次。短训和 12 动作规则复用前次同配置、同协议的逐回合记录。','',
           '## 普通和交叉配置','',header,bar]
    for suite,cn in [('ordinary','普通'),('crossing','三团交叉')]:
        for m in ['dqn',*BASE]:
            lines.append(f'| {cn} · {LABELS[m]} | '+table(subset(methods[m],suite=suite))+' |')
    lines+=['','## 与基线的配对差异','',
            '差值为长训验证选轮 DQN 减相应基线。先对每个任务的种子取均值，再按 15 种解剖成组重采样 10,000 次，普通和交叉任务一起抽取。括号是 95% 百分位区间，只反映该任务面板的抽样波动。','',
            '| 对照 | 安全成功率差 pp | 全靶成功率差 pp | 末靶时间差 s | 冲突率差 pp |','|---|---:|---:|---:|---:|']
    boot=np.random.default_rng(20261201).integers(0,15,(10000,15))
    intervals=[]
    for m in BASE:
        values=[]
        for k in METRICS[:4]:
            diffs=np.array([np.mean([r[k] for r in subset(methods['dqn'],anatomy=a)])-
                            np.mean([r[k] for r in subset(methods[m],anatomy=a)])
                            for a in sorted({r['anatomy'] for r in methods['dqn']})])
            if k!='T_last_deadline_scored_s':diffs*=100.
            low,high=np.percentile(diffs[boot].mean(1),[2.5,97.5])
            values.append(f'{diffs.mean():+.1f} [{low:+.1f}, {high:+.1f}]')
            intervals.append(dict(comparator=m,metric=k,delta=diffs.mean(),low=low,high=high))
        lines.append('| '+LABELS[m]+' | '+' | '.join(values)+' |')
    dump('paired_differences.csv',intervals)
    lines+=['','## 方法与输入','',
            'DQN 使用历史估计、中心线关键点和固定 12 个候选动作（移除回中），通常每 0.5 s 重选，由连续伺服跟踪。Pursuit 使用仓库的 SettleGuard 追踪，自适应 Pursuit 使用 AdaptiveSettleGuard。PAC-NMPC 是仓库的采样式实现，预测 10 步、每次 96 个样本、3 次交叉熵迭代。其超参数沿用原值。','',
            'IPPO 使用归档的原版已训练模型（种子 41、42、43），保留其局部图像、历史、流速估计、可见邻团与粒子编码、13 个语义命令和自带的 SettleGuard。直接读 V3 已获取的当前观测，沿用原编码与候选构造。每次只对当前任务的实际团体下发命令。原训练使用三团与零延迟，配对测试使用与 DQN 相同的一步延迟，单团和双团将缺失邻团槽填零并设为不可见，三团直接使用原输入形状。算法、训练环境、动作语义和频率不同，结果衡量整套控制器在 V3 的表现。','',
            '### 原生三团输入子集','',header,bar]
    for m in ['dqn','ippo','pursuit','rule']:
        lines.append(f'| {LABELS[m]} | '+table(subset(methods[m],n=3))+' |')
    ip=np.sum([r['counts'] for r in methods['ippo']],0)
    lines+=['',f'原版 IPPO 在活跃、未完成且未被协调门控的团级决策中选择经典路线命令 {int(ip[1]):,}/{int(ip.sum()):,} 次（{100*ip[1]/ip.sum():.2f}%）。']
    for m in ['short','dqn']:
        counts=np.sum([r['candidate_counts'] for r in methods[m]],0)
        lines.append(f"{LABELS[m]} 选择标准前进 {counts[0]:,}/{counts.sum():,} 次（{100*counts[0]/counts.sum():.2f}%），选择后退 {counts[2]:,} 次（{100*counts[2]/counts.sum():.2f}%），选择保持 {counts[-1]:,} 次（{100*counts[-1]/counts.sum():.2f}%）。")
    lines+=['','## 近距离粒子压力测试','',
            '用同一测试面板的 15 个普通任务，平移投放时刻使首团立即投放。分别保留原粒子位置，或把一个粒子移到路线前方（初始表面净空 0.07 mm），记录首团前 5 s 或提前终止前的接触。场景指纹逐项核对。本诊断不参与选轮。','',
            '| 方法 | 原布置发生碰撞 | 近距发生碰撞 | 近距平均粒子接触 s | 近距平均位移 mm |','|---|---:|---:|---:|---:|']
    probe=records(LONG/'probe.jsonl')
    previous=records(SHORT/'particle_probe.jsonl')
    ps={m:subset(probe,design=m) for m in ['dqn','ippo','pursuit','adaptive_pursuit','pac_nmpc']}
    ps.update(short=subset(previous,design='combined'),rule=subset(previous,design='rule'))
    ids={(r['base'],r['layout'],r['scenario_id']) for r in ps['rule']}
    assert len(ids)==30
    for m,rs in ps.items():
        p_seeds=sorted({r['seed'] for r in methods[m]})
        assert len(rs)==30*len(p_seeds)
        for s in p_seeds:assert {(r['base'],r['layout'],r['scenario_id']) for r in subset(rs,seed=s)}==ids
    for m in ['dqn',*BASE]:
        a=subset(ps[m],layout='original');b=subset(ps[m],layout='near')
        lines.append(f"| {LABELS[m]} | {sum(r['events']>0 for r in a)}/{len(a)} | {sum(r['events']>0 for r in b)}/{len(b)} | {np.mean([r['particle_contact_s'] for r in b]):.3f} | {np.mean([r['displacement_mm'] for r in b]):.2f} |")
    lines+=['','训练与验证结果保存在 training.jsonl、validation.jsonl 和 selected.json，test.jsonl 包含两个候选轮次的逐回合测试，baselines.jsonl 为原始基线复评，probe.jsonl 为短窗口诊断。metrics.csv 含分种子和分配置指标，paired_differences.csv 为配对差值。','']
    lines+=['复现脚本依次为 `scripts/v3/long_centerline_dqn.py`、`scripts/v3/paired_long_baselines.py`、`scripts/v3/probe_long_baselines.py` 和 `scripts/v3/summarize_long_dqn.py`。模型文件名中标明训练种子和轮次。','']
    (LONG/'REPORT.md').write_text('\n'.join(lines))
    plot(methods)


def plot(methods):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['Long DQN','Short DQN','IPPO','Pursuit','Adaptive pursuit','PAC-NMPC','12-action rule']
    series=['dqn',*BASE]
    fig,axes=plt.subplots(1,4,figsize=(11.2,3.7),sharey=True,layout='constrained')
    for ax,k,title in zip(axes,METRICS[:4],['Safe success (%)','All-target success (%)','Last target (s)','Spacing conflict (%)']):
        scale=1 if k=='T_last_deadline_scored_s' else 100
        vals=[np.mean([r[k] for r in methods[m]])*scale for m in series]
        ax.barh(np.arange(len(names)),vals,color=['#176761']+['#8ca5ac']*6,height=.52)
        ax.set_title(title,fontsize=10)
        for i,v in enumerate(vals):ax.annotate(f'{v:.1f}',(v,i),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
        ax.set_xlim(0, max(5,max(vals)*1.25))
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    axes[0].set_yticks(np.arange(len(names)),names)
    axes[0].invert_yaxis()
    fig.savefig(LONG/'comparison.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
