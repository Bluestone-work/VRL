"""Audit the long-navigation budgets and summarize paired route results."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.long_single_navigation import OUT,BUDGET,ARCHIVE,archived_paths,random_route,test_route
from scripts.v3.single_encounters import read


def write_csv(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest():
    rows=[]
    for j in range(192):
        row,team,flow=random_route(j,'test')
        i=int(team[-1])
        start,target=row['starts'][i],row['targets'][i]
        anatomy=row['task']['anatomy']
        assert test_route(anatomy,start,target) and (anatomy,start,target) not in archived_paths()
        rows.append(dict(index=j,scene_seed=row['task']['seed'],anatomy=anatomy,start=start,target=target,
                         team=team,flow=flow,length_mm=row['length_mm'][i]))
    assert len({r['scene_seed'] for r in rows})==len(rows)
    write_csv(OUT/'test_manifest.csv',rows)


def stats(rows):
    successes=[r for r in rows if r['success']]
    return dict(n=len(rows),success=len(successes),
                collision=sum(r['ending']=='collision' for r in rows),
                wall=sum(r['wall_s']>0 for r in rows),
                particle=sum(r['particle_s']>0 or r['particle_events']>0 for r in rows),
                timeout=sum(r['ending']=='timeout' for r in rows),
                lost=sum(r['ending']=='lost' for r in rows),
                mean_success_s=np.mean([r['elapsed_s'] for r in successes]) if successes else float('nan'),
                penalized_s=np.mean([r['time_s'] for r in rows]))


def curves(episodes):
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.6),layout='constrained',sharey=True)
    for ax,(method,rows) in zip(axes,episodes.items()):
        x=np.arange(1,len(rows)+1) if method=='dqn' else np.cumsum([r['steps'] for r in rows])/1000
        mixed=next(i for i,r in enumerate(rows) if r['phase']=='mixed')
        ax.axvspan(x[mixed],x[-1],color='#ece7d9',label='Mixed training')
        for key,label,color in [('success','Success','#137b78'),('collision','Collision','#ba593d')]:
            y=np.array([r['ending']==key for r in rows],float)
            ax.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid')*100,color=color,label=label,lw=1.8)
        ax.set(title=method.upper(),xlabel='Completed episodes' if method=='dqn' else 'Environment steps (thousands)',ylim=(0,100))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Last 100 rollouts (%)')
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/'training_curves.png',dpi=160)
    plt.close(fig)


def report():
    tests=read(OUT/'test.jsonl')
    with (OUT/'test_manifest.csv').open() as f:
        held=list(csv.DictReader(f))
    episodes={m:read(OUT/m/'episodes.jsonl') for m in BUDGET}
    by={key:[r for r in tests if r['policy']==key] for key in dict.fromkeys(r['policy'] for r in tests)}
    assert len(by)==8
    for group in by.values():
        assert len(group)==len(held)==192 and len({r['index'] for r in group})==192
        for r in group:
            spec=held[r['index']]
            assert all(str(r[k])==spec[k] for k in ('scene_seed','anatomy','start','target','team','flow'))
            assert r['ending'] in ('collision','timeout','success','lost')
    held_routes={(r['anatomy'],int(r['start']),int(r['target'])) for r in held}
    train_table=[]
    for m,rows in episodes.items():
        status=json.loads((OUT/m/'status.json').read_text())
        assert [r['index'] for r in rows]==list(range(len(rows)))
        assert not ({r['scene_seed'] for r in rows} & {int(r['scene_seed']) for r in held})
        assert not ({(r['anatomy'],r['start'],r['target']) for r in rows} & held_routes)
        assert all(r['ending'] in ('collision','success','timeout','lost','budget_cut') for r in rows)
        assert sum(r['steps'] for r in rows)==status['env_steps']
        assert sum(r['learning_decisions'] for r in rows)==status['decisions']
        assert all(r['safe']==r['success']==(r['ending']=='success') for r in rows)
        assert (status['env_steps'] if m=='ppo' else len(rows))==BUDGET[m]
        assert (not any(r['ending']=='budget_cut' for r in rows)) if m=='dqn' else (sum(r['ending']=='budget_cut' for r in rows)<=1)
        assert status['example_coverage']=={'windows':627,'approaches':3555}
        mixed=next(i for i,r in enumerate(rows) if r['phase']=='mixed')
        assert not any(r['special'] for r in rows[:mixed])
        train_table.append(dict(status,random_only_episodes=mixed,random_only_steps=sum(r['steps'] for r in rows[:mixed]),
                special_rollouts=sum(r['special'] for r in rows),budget_cut=sum(r['ending']=='budget_cut' for r in rows),
                endings=dict(Counter(r['ending'] for r in rows))))
    curves(episodes)
    names={'rule':'局部几何规则','frozen_wall':'上轮冻结的避壁策略'}
    for m in BUDGET:
        for key,label in [('early','早期'),('before_special','加入特殊集前'),('final','最终')]:
            names[m+'_'+key]=m.upper()+' '+label
    metrics=[]
    for name,group in by.items():
        metrics.append(dict(policy=name,subset='all',**stats(group)))
        for flow in sorted({r['flow'] for r in group}):
            metrics.append(dict(policy=name,subset=flow,**stats([r for r in group if r['flow']==flow])))
        bins=[('≤10 mm',0,10),('10–40 mm',10,40),('40–120 mm',40,120),('>120 mm',120,np.inf)]
        for lab,lo,hi in bins:
            part=[r for r in group if lo<r['length_mm']<=hi]
            if part:
                metrics.append(dict(policy=name,subset=lab,**stats(part)))
    write_csv(OUT/'metrics.csv',metrics)
    actions={}
    action_rows=[]
    for policy,group in by.items():
        c=np.sum([r['action_counts'][int(r['team'][-1])] for r in group],axis=0)
        actions[policy]=c
        action_rows.extend(dict(policy=policy,action=j,count=int(v),fraction=float(v/c.sum()))
                           for j,v in enumerate(c))
    write_csv(OUT/'action_frequencies.csv',action_rows)
    (OUT/'budget_audit.json').write_text(json.dumps(train_table,indent=2))
    doc=['# 单团随机起终点长训练','','## 训练设置','',
         'DQN 和 PPO 从随机权重开始，共用 12 个局部动作、四帧观测、分叉阶段点和原来的血流奖励。每次投放一个颗粒团。随机起点从团体放得下的血管分支内部节点抽取，终点按已有的分支采样器抽取，两者沿管腔至少相距 1 mm。训练覆盖弱流、强流、脉动流和突变流。局部策略只读取已注册的目标向量、双视角派生的壁距、跟踪速度和粒子信息，血流真值用于仿真和训练奖励。','',
         '首次触壁或接触粒子立即判碰撞，若同一步到靶优先计碰撞。成功要求物理位置到达正确分支的目标容差。原生超时与流出计算域分别记为超时、失团。路线时限为 min(120, max(15, 8 + 2 × 路长毫米)) 秒。','',
         '| 算法 | 投放回合（含最后预算截段） | 环境步 | 动作决策 | 参与在线更新的决策 | 在线梯度更新 | 辅助梯度更新 | 从投放开始的特殊回合 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in train_table:
        doc.append(f"| {s['method'].upper()} | {s['episodes']} | {s['env_steps']:,} | {s['decisions']:,} | {s['trained_decisions']:,} | {s['updates']:,} | {s['aux_updates']} | {s['special_rollouts']} |")
    d,p=train_table
    early_steps={m:sum(x['steps'] for x in rows[:(192 if m=='dqn' else 288)]) for m,rows in episodes.items()}
    doc+=['',f"DQN 完成 {d['episodes']} 个自然终止回合。PPO 按实际模拟器 env.step 计满 1M，每步 0.1 s，动作通常保持五步，在阶段点可提前改选。PPO 的最后预算截段为 {p['budget_cut']} 个，截段的 {p['decisions']-p['trained_decisions']} 个决策未用于回报更新。两算法各用一个训练随机种子。早期权重取第 8 个采样批次，对应 DQN 第 192 回合（{early_steps['dqn']:,} 环境步）和 PPO 第 {early_steps['ppo']:,} 环境步。",'',
          f"前 {d['random_only_episodes']} 个 DQN 回合、前 {p['random_only_steps']:,} 个 PPO 环境步全部使用随机路线。此后交替采样随机路线和扩充训练集中的原场景，两类均从投放起闭环执行。同时，两种网络用全部 627 个带 12 动作重放结果的窗口学习安全动作偏好，用 3,555 个沿途观测学习触壁预警。不同安全动作均计为可取。辅助风险头用于训练共享编码器，部署时由 DQN 或 PPO 单独选动作。离线样本未计入在线步数，PPO 的概率比始终用对应的在线采样策略计算。",'',
          '训练沿用基础 DQN 和 PPO 的壁距射线输入。上轮冻结避壁策略另有两幅理想局部轮廓输入。早期与加入特殊集前的结果可检查纯随机路线下延长训练的变化，末段比较同时包含继续在线训练、特殊路线和辅助损失三项变化。','',
          '![训练轨迹，滚动 100 回合](training_curves.png)','','## 独立路线测试','',
          f"全部策略贪心或确定性执行于相同的 {len(held)} 个新场景种子（{len(held_routes)} 个不同的解剖、起点、终点组合）。预先按稳定哈希划分成对的起终点，并排除扩充训练集原路线。不同场景可以共享血管分支。测试使用与长训练相同的首次碰撞终止规则。",'',
          '| 策略 | 安全到靶 | 首次碰撞 | 超时 | 失团 | 成功回合平均用时（s） | 含失败时限的平均计分（s） |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['subset']=='all':
            doc.append(f"| {names[r['policy']]} | {r['success']}/{r['n']} | {r['collision']} | {r['timeout']} | {r['lost']} | {r['mean_success_s']:.2f} | {r['penalized_s']:.2f} |")
    doc+=['','首次碰撞即终止，所以此处的到靶率也就是安全到靶率。第六列仅在成功回合取平均，末列为每个失败回合赋予其原任务时限后再取平均。','']
    for m in BUDGET:
        pre={r['index']:r for r in by[m+'_before_special']}
        early={r['index']:r for r in by[m+'_early']}
        final={r['index']:r for r in by[m+'_final']}
        for label,a,b in [('早期到加入特殊集前',early,pre),('加入特殊集前到最终',pre,final)]:
            gain=sum(b[i]['success'] and not a[i]['success'] for i in b)
            loss=sum(a[i]['success'] and not b[i]['success'] for i in b)
            doc.append(f"- {m.upper()} {label}，配对新增安全到靶 {gain} 个，原本安全到靶后变为失败 {loss} 个。")
    doc+=['','## 实际选了哪些动作','','动作 0 指向预先规划的下一个阶段点，每次决策可随目标向量转动。动作 1 为短进、2 为后退、3 至 10 为向前并向八个截面方向偏移、11 为保持。下表汇总独立测试中的实际决策，长回合会贡献更多决策。','',
          '| 权重 | 总决策数 | 前进（动作 0） | 最常用动作及占比 | 次常用动作及占比 |',
          '|---|---:|---:|---|---|']
    for policy,c in actions.items():
        top=np.argsort(-c,kind='stable')[:2]
        shares=c/c.sum()*100
        doc.append(f"| {names[policy]} | {c.sum():,} | {shares[0]:.2f}% | {top[0]}（{shares[top[0]]:.2f}%） | {top[1]}（{shares[top[1]]:.2f}%） |")
    safe=np.load(ARCHIVE/'training_set.npz')['safe']
    doc+=['',f"627 个训练窗口中，{sum(safe.any(1)&~safe.all(1))} 个同时包含能安全到靶和不能安全到靶的动作，为辅助动作偏好损失提供监督。其余窗口中 {sum(safe.all(1))} 个所有动作在几何策略接续后都能安全到靶，{sum(~safe.any(1))} 个均不能；全部窗口都参与短时壁面风险辅助训练。两种模型在部署时都仅用原来的局部观测选动作。末段在线场景分布与训练损失同时改变，当前数据无法分离各自对退化或改善的贡献。",'',
          '[动作频率](action_frequencies.csv) · [逐流况和路长分组](metrics.csv) · [测试场景清单](test_manifest.csv) · [逐回合测试结果](test.jsonl) · [训练预算核验](budget_audit.json)','',
          'DQN 权重依次为 [早期](dqn/early.pt)、[加入特殊集前](dqn/before_special.pt)、[最终](dqn/final.pt)。PPO 权重依次为 [早期](ppo/early.pt)、[加入特殊集前](ppo/before_special.pt)、[最终](ppo/final.pt)。','']
    (OUT/'REPORT.md').write_text('\n'.join(doc))


if __name__=='__main__':
    if sys.argv[1:] == ['--manifest']:
        manifest()
    else:
        report()
