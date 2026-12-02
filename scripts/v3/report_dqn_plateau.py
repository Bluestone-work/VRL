"""Plot logged training and paired checkpoint tests for the DQN continuation."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.check_dqn_plateau import OUT,BASE,STAGES,NAMES


def read(p):
    return list(map(json.loads,p.read_text().splitlines()))


def write_csv(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def train_summary(rows):
    return dict(n=len(rows),safe=sum(r['safe'] for r in rows),collision=sum(r['ending']=='collision' for r in rows),
                timeout=sum(r['ending']=='timeout' for r in rows),lost=sum(r['ending']=='lost' for r in rows),
                mean_reward=np.mean([r['decision_reward_sum'] for r in rows]),
                mean_length=np.mean([r['length_mm'] for r in rows]))


def report():
    train=read(OUT/'dqn/episodes.jsonl')
    assert len(train)==2400 and train[:2000]==read(BASE/'dqn/episodes.jsonl')
    assert all(r['index']==i and r['ending']!='budget_cut' for i,r in enumerate(train))
    more=train[2000:]
    assert all(r['phase']=='mixed' for r in more) and sum(r['special'] for r in more)==200
    blocks=[]
    for start in range(0,2400,200):
        group=train[start:start+200]
        for source in ('all','random','special'):
            sub=[r for r in group if source=='all' or r['special']==(source=='special')]
            if sub:
                blocks.append(dict(start=start+1,end=start+200,source=source,**train_summary(sub)))
    write_csv('training_blocks.csv',blocks)
    with (BASE/'test_manifest.csv').open() as f:
        original=list(csv.DictReader(f))
    fresh=json.loads((OUT/'additional_panel.json').read_text())
    panels={'original':original,'additional':fresh}
    summaries=[]
    selected={}
    for stage in STAGES:
        additional=read(OUT/f'test_{stage}.jsonl')
        both=(read(BASE/f'dqn_{NAMES[stage]}_test.jsonl')+additional) if stage in NAMES else additional
        assert len(both)==384
        by_index={r['index']:r for r in both}
        for panel,manifest in panels.items():
            group=[by_index[int(r['index'])] for r in manifest]
            for row,ref in zip(group,manifest):
                assert all(str(row[k])==str(ref[k]) for k in ('scene_seed','anatomy','start','target','flow'))
            selected[panel,stage]=np.array([r['safe'] for r in group],int)
            metrics={k:sum(r['ending']==k for r in group) for k in ('success','collision','timeout','lost')}
            assert sum(metrics.values())==len(group)==192
            summaries.append(dict(panel=panel,episode=stage,n=len(group),**metrics))
    write_csv('checkpoint_results.csv',summaries)
    paired=[]
    for panel in panels:
        # Re-sample matched routes as pairs. This measures route variability for these weights.
        ix=np.random.default_rng(331).integers(192,size=(20000,192))
        for before,after in [*zip(STAGES,STAGES[1:]),(2000,2400),(1600,2400)]:
            delta=selected[panel,after]-selected[panel,before]
            lo,hi=np.percentile(100*delta[ix].mean(1),[2.5,97.5])
            paired.append(dict(panel=panel,before=before,after=after,gained=sum(delta==1),
                               lost=sum(delta==-1),delta_pp=100*delta.mean(),low_pp=lo,high_pp=hi))
    write_csv('paired_changes.csv',paired)

    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(3,1,figsize=(8.7,8.7),layout='constrained',sharex=True)
    ag=[r for r in blocks if r['source']=='all']
    end=[r['end'] for r in ag]
    for key,label,col in [('safe','安全到靶','#12796a'),('collision','首次碰撞','#ba5838')]:
        axs[0].plot(end,[100*r[key]/r['n'] for r in ag],'-o',color=col,label=label,ms=4)
    axs[0].set(title='训练中的随机探索，每 200 回合汇总',ylabel='回合占比（%）',ylim=(0,80))
    for group,label,c in [('random','随机路线','#325c9c'),('special','特殊路线','#b66a35')]:
        a=[r for r in blocks if r['source']==group]
        axs[1].plot([r['end'] for r in a],[r['mean_reward'] for r in a],'-o',ms=4,color=c,label=label)
    axs[1].set(title='训练回报按路线来源分开统计',ylabel='平均每回合回报')
    for panel,label,symbol,c in [('original','原 192 条路线','o','#31588d'),('additional','新增 192 条路线','s','#2c826b')]:
        a=[r for r in summaries if r['panel']==panel]
        axs[2].plot([r['episode'] for r in a],[100*r['success']/r['n'] for r in a],
                    '-'+symbol,color=c,ms=5,label=label)
    axs[2].set(title='固定权重的贪心评估，折线仅连接实测点',ylabel='安全到靶（%）',xlabel='已完成的 DQN 训练回合',ylim=(0,80))
    for ax in axs:
        ax.axvline(1600,color='.52',ls='--',lw=.9)
        ax.axvline(2000,color='.60',ls=':',lw=.9)
        ax.legend(frameon=False,loc='best',ncol=2)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    axs[2].set_xticks([192,400,800,1200,1600,2000,2192,2400])
    fig.suptitle('DQN 单团导航　|　第 1,600 回合后混训，第 2,000 回合后续训',fontsize=14)
    fig.savefig(OUT/'dqn_curves.png',dpi=170)
    print(summaries)
    print(paired[-6:])


if __name__=='__main__':
    report()
