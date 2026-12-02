"""Audit matched training and report validation-selected and fixed-budget performance."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.eval_flow_arms import OUT,MODES,STOPS,read
from scripts.v3.eval_dqn_10000 import write_csv
from scripts.v3.train_flow_arms import PREVIOUS

LABELS={'none':'无新增观测','oracle_speed':'真值大小','oracle_vector':'真值三维向量','tracer':'相机粒子测速','drift':'团运动残差','rule':'局部几何规则','baseline':'原 10,000 回合 DQN'}


def table(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def audit():
    panel=json.loads((OUT/'new_routes.json').read_text())
    keys={(r['anatomy'],r['start'],r['target']) for r in panel}
    seeds={r['scene_seed'] for r in panel}
    original=(PREVIOUS/'dqn/episodes.jsonl').read_bytes()
    prior=json.loads((PREVIOUS/'dqn/status.json').read_text())
    schedule=None
    budget=[]
    for arm in MODES:
        p=OUT/arm/'dqn'
        assert (p/'episodes.jsonl').read_bytes().startswith(original)
        rows=read(p/'episodes.jsonl')
        assert len(rows)==STOPS[-1] and not keys & {(r['anatomy'],r['start'],r['target']) for r in rows}
        assert not seeds & {r['scene_seed'] for r in rows}
        more=rows[10000:]
        seq=[(r['index'],r['scene_seed'],r['start'],r['target'],r['flow'],r['special'],r['team']) for r in more]
        if schedule is not None:
            assert schedule==seq
        schedule=seq
        assert sum(r['special'] for r in more)==1200
        assert all(r['ending'] in ('collision','lost','timeout','success') for r in more)
        s=json.loads((p/'status.json').read_text())
        budget.append(dict(arm=arm,episodes=len(more),steps=sum(r['steps'] for r in more),
                       decisions=sum(r['learning_decisions'] for r in more),online=s['updates']-prior['updates'],aux=s['aux_updates']-prior['aux_updates']))
    write_csv(OUT/'training_audit.csv',budget)


def main():
    audit()
    monitor=json.loads((OUT/'results.json').read_text())
    chosen=json.loads((OUT/'selected.json').read_text())
    results={(r['arm'],int(r['checkpoint'])):r for r in table('confirmation.csv')}
    by_flow={(r['arm'],int(r['checkpoint']),r['flow']):r for r in table('by_flow.csv')}
    fig,ax=plt.subplots(figsize=(7.6,4),layout='constrained')
    for arm in MODES:
        g=[r for r in monitor if r['arm']==arm]
        ax.plot([10000]+[r['checkpoint'] for r in g],[100*117/192]+[100*r['safe']/192 for r in g],'-o',label=arm)
    ax.set(xlabel='Cumulative DQN episodes',ylabel='Safe arrivals (%)',xticks=[10000,*STOPS])
    ax.legend(frameon=False,ncol=3)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'validation.png',dpi=170)
    plt.close(fig)
    doc=['# 单团 DQN 血流观测的配对长训','','五组均恢复原第 10,000 回合的权重、优化器、目标网络、回放与抽样状态。同一个种子，每组新增 2,400 个自然终止回合。训练任务顺序一致，随机起终点与扩充训练集原场景各 1,200 回合。每条轨迹的步数及梯度更新数可随策略而变化。每 600 回合保存权重，保留原来的血流奖励和 12 动作。','',
        '输入均扩展四列，公共起点的新增输入权重为零。历史回放及归档的离线辅助样本缺失新增流速，统一置零并标记无效。新数据随在线回放逐步取代旧数据。有效时，速度以 mm/s 计，按 0.1 mm/s 缩放后作反双曲正弦变换。速度三分量投影到当前阶段点切向和两个动作截面方向。大小组只有模长。真值取决策时团心的模拟血流，相机组信息受曝光延迟影响。','',
        '粒子测速组从前后两个决策所见的双视角帧配对可见被动粒子，筛除不可配对和较远的检测，取位移速度中位数。质量值依据匹配数与距离构造，缺测为零。团运动残差组用两个有效曝光间的团位移速度减同期已发平均指令的标称速度，含执行偏差和近壁动力学效应。所有策略都只从各自输入选动作。相机为仿真；物理真值仅在真值组作为策略输入，并在评估阶段用于两种估计器的误差统计。','',
        '## 固定预算与验证选型','','复用上轮已公开的 192 条路线作验证。同一学习分支内，依次按多安全到靶、少碰撞、较短计分时间、较早轮次选择一个权重。另提前固定 192 条新路线，仅用于确认。核对任务种子、解剖及有序起终点；各集合可共享部分血管分支。新路线同时测试各组验证选型权重和固定第 12,400 回合权重。','',
        '| 观测 | 10,600 | 11,200 | 11,800 | 12,400 | 选中轮次 |','|---|---:|---:|---:|---:|---:|']
    for arm in MODES:
        g=[r for r in monitor if r['arm']==arm]
        doc.append('| '+LABELS[arm]+' | '+' | '.join(str(r['safe']) for r in g)+f' | {chosen[arm]:,} |')
    doc+=['','表中均为 192 条验证路线的安全到靶数。','',
          '![各组固定路线验证曲线](validation.png)','','## 新路线确认','',
          '| 控制或观测 | 测试权重 | 安全到靶 | 首次碰撞 | 超时 | 失团 | 平均计分时间（s） | 突变流安全到靶 | 固定末轮安全到靶 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,k in [('rule',0),('baseline',10000),*chosen.items()]:
        r=results[arm,k]
        jump=by_flow[arm,k,'jump']
        fixed=results[arm,STOPS[-1]]['safe'] if arm in MODES else '—'
        doc.append(f"| {LABELS[arm]} | {k or '—'} | {r['safe']}/192 | {r['collision']} | {r['timeout']} | {r['lost']} | {float(r['mean_time']):.2f} | {jump['safe']}/{jump['n']} | {fixed} |")
    paired=[]
    ix=np.random.default_rng(935).integers(192,size=(10000,192))
    for stage,locks in [('selected',chosen),('final',{arm:STOPS[-1] for arm in MODES})]:
        a=read(OUT/f"confirm_none_{locks['none']}.jsonl")
        for arm in MODES:
            b=read(OUT/f'confirm_{arm}_{locks[arm]}.jsonl')
            assert [r['index'] for r in a]==[r['index'] for r in b]
            delta=np.array([int(v['safe'])-int(u['safe']) for u,v in zip(a,b)])
            lo,hi=np.percentile(delta[ix].mean(1)*100,[2.5,97.5])
            paired.append(dict(stage=stage,arm=arm,saved=sum(delta==1),harmed=sum(delta==-1),delta_pp=delta.mean()*100,low_pp=lo,high_pp=hi))
    write_csv(OUT/'paired.csv',paired)
    doc+=['','在同一批新路线上，下面逐条比较各组验证选中的权重与无新增观测组验证选中的权重。按路线配对重采样 10,000 次，区间只反映此训练种子下的路线差异。','',
          '| 观测 | 新增安全到靶 | 原安全路线变为失败 | 净变化（百分点） | 描述性 95% 区间（百分点） |',
          '|---|---:|---:|---:|---:|']
    for row in paired:
        if row['stage']=='selected' and row['arm']!='none':
            doc.append(f"| {LABELS[row['arm']]} | {row['saved']} | {row['harmed']} | {row['delta_pp']:+.1f} | {row['low_pp']:.1f} 至 {row['high_pp']:.1f} |")
    doc+=['','## 相机估计质量','','统计仅覆盖该策略实际访问的状态。覆盖率分母为全部决策；RMSE 为有效测量的三轴分量均方根误差，方向余弦只统计两向量均为非零的情形。无覆盖时误差未定义。','',
          '| 验证选中策略 | 有效决策 / 全部 | 有效率 | 分量 RMSE（mm/s） | 同批真值分量 RMS（mm/s） | 平均方向余弦 |','|---|---:|---:|---:|---:|---:|']
    for arm in ('tracer','drift'):
        r=results[arm,chosen[arm]]
        valid=int(r['flow_valid'])
        rms=np.sqrt(float(r['flow_truth_energy'])/max(1,3*valid))
        doc.append(f"| {LABELS[arm]} | {valid}/{r['flow_decisions']} | {float(r['flow_valid_fraction']):.1%} | {float(r['flow_rmse']):.3f} | {rms:.3f} | {float(r['flow_cosine']):.3f} |" if valid else f"| {LABELS[arm]} | 0/{r['flow_decisions']} | 0% | — | — | — |")
    if (OUT/'blank_channels.csv').exists():
        doc+=['','## 同一权重的输入消融','','同一组已冻结权重在全部 192 条新路线上重放，新增观测的三列速度和有效标志同时置零。该诊断测量训练后对这些输入的依赖；置零可能偏离真值组的训练分布。','',
              '| 观测 | 正常输入安全到靶 | 屏蔽输入安全到靶 | 实际输入救回 / 损失 |','|---|---:|---:|---:|']
        for r in table('blank_channels.csv'):
            doc.append(f"| {LABELS[r['arm']]} | {r['with_channels']} | {r['blank_channels']} | {r['gained_by_input']} / {r['lost_by_input']} |")
    doc+=['','[训练核验](training_audit.csv) · [验证曲线数据](metrics.csv) · [独立结果](confirmation.csv) · [分流况](by_flow.csv) · [配对增减及区间](paired.csv) · [新路线清单](new_routes.json)','',
          '验证选择的权重为 '+ '、'.join(f"[{LABELS[a]}]({a}/dqn/at_{k}.pt)" for a,k in chosen.items())+'。每组最终权重与可续训状态保存在对应的 dqn 目录。','']
    (OUT/'REPORT.md').write_text('\n'.join(doc))


if __name__=='__main__':
    main()
