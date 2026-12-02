"""Validate the complete continuation and plot the paired learning curve."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.eval_dqn_10000 import OUT,PLATEAU,CHECKPOINTS,get_panels,ckpt,read,write_csv


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify():
    log=read(OUT/'dqn/episodes.jsonl')
    assert len(log)==10000 and log[:2400]==read(PLATEAU/'dqn/episodes.jsonl')
    tail=log[2400:]
    assert all(r['index']==i and r['safe']==(r['ending']=='success') and
               r['ending'] in ('collision','success','timeout','lost') for i,r in enumerate(log))
    assert all(r['special']==(r['index']%2==1) and r['phase']=='mixed' for r in tail)
    panels=sum((list(p) for p in get_panels()),[])
    assert not ({int(r['scene_seed']) for r in panels} & {r['scene_seed'] for r in log})
    assert not ({(r['anatomy'],int(r['start']),int(r['target'])) for r in panels} &
                {(r['anatomy'],r['start'],r['target']) for r in log})
    status=json.loads((OUT/'dqn/status.json').read_text())
    assert status['episodes']==len(log) and status['env_steps']==sum(r['steps'] for r in log)
    assert status['decisions']==sum(r['learning_decisions'] for r in log)
    state=torch.load(OUT/'dqn/resume.pt',weights_only=False,map_location='cpu')
    last=torch.load(OUT/'dqn/final.pt',weights_only=True)
    at_budget=torch.load(ckpt(10000),weights_only=True)
    assert state['counts'][0]==10000 and all(torch.equal(w,state['net'][k]) and
                                              torch.equal(w,at_budget[k]) for k,w in last.items())
    return log,status


def plot(log,curve):
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(8.4,6.9),layout='constrained',sharex=True)
    axes[0].plot([int(r['checkpoint']) for r in curve['original']],
                 [100*int(r['safe'])/int(r['n']) for r in curve['original']],'-o',color='#2374a7',label='第一批 192 条路线')
    axes[0].plot([int(r['checkpoint']) for r in curve['additional']],
                 [100*int(r['safe'])/int(r['n']) for r in curve['additional']],'-s',color='#26856c',label='第二批 192 条路线')
    axes[0].set(ylabel='安全到靶率（%）',title='固定路线评估，每步选取最高分动作')
    episodes=np.arange(250,10001,250)
    for flag,lab,color in [(False,'随机起终点','#2374a7'),(True,'扩充集原场景','#a45d36')]:
        xs=[]; ys=[]
        for end in episodes:
            group=[r for r in log[end-250:end] if r['special']==flag]
            if group:
                xs.append(end)
                ys.append(100*np.mean([r['safe'] for r in group]))
        axes[1].plot(xs,ys,'-o',ms=2.4,color=color,label=lab)
    axes[1].set(ylabel='安全到靶率（%）',xlabel='DQN 累计完成的导航回合',title='训练表现，按每 250 个回合内的两种场景分别统计')
    for ax in axes:
        ax.axvline(2400,ls='--',lw=.9,color='.45')
        ax.set_ylim(0,100)
        ax.legend(frameon=False,ncol=2)
        ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False)
    axes[1].set_xticks([0,1600,2400,3600,4800,6000,7200,8400,9600,10000])
    axes[1].tick_params(axis='x',labelsize=8,rotation=25)
    fig.savefig(OUT/'learning_curve.png',dpi=170)
    plt.close(fig)


def main():
    log,s=verify()
    previous=table(PLATEAU/'checkpoint_results.csv')
    monitor=table(OUT/'monitor.csv')
    assert len(monitor)==3*len(CHECKPOINTS)
    curves={k:[r for r in previous if r['panel']==k and int(r['episode'])<2400] for k in ('original','additional')}
    for k,rows in curves.items():
        curves[k]=[dict(r,checkpoint=r['episode'],safe=r['success']) for r in rows]+[r for r in monitor if r['panel']==k]
    plot(log,curves)
    confirm=table(OUT/'confirm.csv')
    selection=json.loads((OUT/'selection.json').read_text())['checkpoint']
    assert {r['checkpoint'] for r in confirm}==set(map(str,[2400,10000,selection,'rule']))
    ci=[]
    actions=[]
    base=read(OUT/'confirm_2400.jsonl')
    ix=np.random.default_rng(835).integers(192,size=(20000,192))
    for g in confirm:
        rows=read(OUT/f"confirm_{g['checkpoint']}.jsonl")
        assert [r['index'] for r in base]==[r['index'] for r in rows]
        counts=np.sum([r['action_counts'][int(r['team'][-1])] for r in rows],axis=0)
        actions.extend(dict(checkpoint=g['checkpoint'],action=j,count=int(c),fraction=float(c/counts.sum()))
                       for j,c in enumerate(counts))
        change=np.array([int(r['safe'])-int(b['safe']) for b,r in zip(base,rows)])
        lo,hi=np.percentile(100*change[ix].mean(axis=1),[2.5,97.5])
        ci.append(dict(checkpoint=g['checkpoint'],gained=sum(change==1),harmed=sum(change==-1),
                       change_pp=100*change.mean(),ci_low=lo,ci_high=hi))
    write_csv(OUT/'confirm_paired.csv',ci)
    write_csv(OUT/'confirm_actions.csv',actions)
    notes=['# 单团 DQN 累计 10,000 回合','',
      f"从第 2,400 回合的完整训练状态续训，同步恢复在线网络、目标网络、Adam 优化器、16,384 条经验的回放缓冲、辅助风险头、抽样顺序及随机数状态。共新增 7,600 个完整回合，其中随机起终点和扩充集中的原场景各 3,800 个。沿用 12 动作、原回报、4% 随机探索、每批 24 回合及末段辅助训练。首次碰撞、正确分支到靶、超时或流出计算域即结束。",'',
      f"累计实跑 {s['env_steps']:,} 个仿真步、{s['decisions']:,} 次动作决策、{s['updates']:,} 次在线梯度更新与 {s['aux_updates']:,} 次辅助更新。训练使用一个随机种子。",'',
      '## 固定路线曲线','','前两批路线各含 192 组不同的解剖、起点和终点组合。此次将它们作为监测和选权重的验证集。从既有第 2,400 回合开始，每约 1,200 回合保存并评估一次，同时保留终点权重。选型按合计安全到靶数、较少碰撞、较短含失败时限的平均用时、较早轮次依次排序。','',
      '| 训练回合 | 第一批安全到靶 | 第二批安全到靶 | 合计安全到靶 | 合计碰撞 |','|---:|---:|---:|---:|---:|']
    for n in CHECKPOINTS:
        a,b,c=[r for r in monitor if int(r['checkpoint'])==n]
        notes.append(f"| {n:,} | {a['safe']}/192 | {b['safe']}/192 | {c['safe']}/384 | {c['collision']} |")
    notes+=['','![训练及固定路线曲线](learning_curve.png)','','## 独立确认','','选定权重后使用另外 192 组事先确定的新起终点。此批数据仅用于确认，路线和场景种子已与训练及两个监测集核对。血管解剖模型可重复。首次碰撞即结束，因此到靶即为安全到靶。','',
      '| 策略或轮次 | 安全到靶 | 碰撞 | 超时 | 失团 | 平均计分时间（秒） | 相对 2,400 回合新增成功 / 新增失败 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for r,delta in zip(confirm,ci):
        name='局部几何规则' if r['checkpoint']=='rule' else f"DQN {int(r['checkpoint']):,}"
        notes.append(f"| {name} | {r['safe']}/192 | {r['collision']} | {r['timeout']} | {r['lost']} | {float(r['mean_scored_s']):.2f} | {delta['gained']} / {delta['harmed']} |")
    for d in ci:
        if d['checkpoint'] in {str(selection),'10000'} and d['checkpoint']!='2400':
            notes+=['',f"第 {int(d['checkpoint']):,} 回合相对第 2,400 回合的独立安全到靶率变化为 {d['change_pp']:+.1f} 个百分点。按相同路线配对重采样 20,000 次，描述性 95% 区间为 {d['ci_low']:.1f} 至 {d['ci_high']:.1f} 个百分点，仅量化此组路线差异。"]
    sel_link='../dqn_plateau/dqn/at_2400.pt' if selection==2400 else f'dqn/at_{selection}.pt'
    notes+=['',f"验证选中第 {selection:,} 回合。[选中权重]({sel_link}) · [10,000 回合权重](dqn/at_10000.pt) · [完整可续训状态](dqn/resume.pt)",'',
            '[验证结果](monitor.csv) · [独立确认](confirm.csv) · [配对变化](confirm_paired.csv) · [独立动作频率](confirm_actions.csv) · [训练回合](dqn/episodes.jsonl) · [独立确认场景](confirm_panel.json)','']
    (OUT/'REPORT.md').write_text('\n'.join(notes))


if __name__=='__main__':
    main()
