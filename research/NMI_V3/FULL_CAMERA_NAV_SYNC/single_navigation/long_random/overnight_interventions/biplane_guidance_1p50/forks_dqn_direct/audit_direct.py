"""Verify route identities, disjoint training, actions, and inference without rule scoring."""
import csv
import json
import sys
from multiprocessing import get_context
from pathlib import Path
from collections import Counter

import numpy as np
import torch

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from scripts.v3 import overnight_intervention_dqn as exp
from scripts.v3 import full_navigation_episode
from scripts.v3.train_biplane_forks import assess, route_key, run_case
from marl.v3 import navigation_controls, local_camera

OUT=Path(__file__).resolve().parent


def read(path):
    with path.open() as f: return list(csv.DictReader(f))


def count(rows):
    return [sum(r['ending']==k for r in rows) for k in ('success','collision','timeout','lost')]


def decision_notes(confirmed):
    overlap=sum(r['wall'] and r['particle'] for r in confirmed)
    notes=[f'直接 DQN 有 {overlap} 条路线在同一步既触壁又碰到粒子，两列均计入。']
    for ending,label in [('timeout','超时'),('success','安全到达')]:
        actions=[r['action_counts'] for r in confirmed if r['ending']==ending]
        hold=sum(a[-1] for a in actions)
        total=sum(sum(a) for a in actions)
        if total:
            notes.append(f'{label}路线共 {total:,} 次选点，其中 {hold:,} 次（{100*hold/total:.2f}%）选了保持当前位置。')
    return '\n\n'.join(notes)


def blocked(*args,**kwargs):
    raise AssertionError('Unexpected use of rule scoring, optical prior or residual values')


def main():
    torch.set_num_threads(1)
    points=json.loads((exp.OUT/'panels.json').read_text())
    confirmed=json.loads((OUT/'confirm.json').read_text())
    selected=json.loads((OUT/'selection.json').read_text())
    valid=read(OUT/'validation.csv')
    n=int(selected['episodes'])
    assert len(valid)==11 and [int(r['episodes']) for r in valid]==list(range(0,10001,1000))
    assert int(max(valid[1:],key=lambda r:(int(r['safe']),-int(r['collision']),-float(r['mean_scored_s']),-int(r['episodes'])))['episodes'])==n
    train=[row for f in sorted((OUT/'batches').glob('*.json')) for row in json.loads(f.read_text())]
    assert len(train)==10000 and len({r['index'] for r in train})==10000
    for panel in points.values():
        assert {route_key(r) for r in train}.isdisjoint(route_key(r) for r in panel)
        assert {r['scene_seed'] for r in train}.isdisjoint(r['scene_seed'] for r in panel)
    assert len(confirmed)==len(points['confirm'])==768
    assert all(all(row[k]==v for k,v in case.items()) for row,case in zip(confirmed,points['confirm'],strict=True))
    assert all(sum(r['action_counts'])==r['decisions'] and len(r['action_counts'])==12 for r in train+confirmed)
    path=OUT/f'direct_forks_{n}.pt'
    # Greedy test and training both use the same direct network. No reference scores are available here.
    full_navigation_episode.visual_choice=exp.visual_choice=navigation_controls.visual_choice=local_camera.rule_choice=blocked
    exp.Q.forward=exp.optical.Optics.__call__=blocked
    for i in (0,37,191):
        ref=confirmed[i]
        row,_=run_case(('direct',ref['index'],'test',str(path),0.,0))
        assert row==ref
    if n==10000:
        last=confirmed
    else:
        with get_context('fork').Pool(20) as pool:
            last=assess(pool,OUT/'direct_forks_10000.pt',points['confirm'],'direct')
        exp.save_json(OUT/'confirm_last.json',last)
    archive=read(OUT.parent/'forks_routes.csv')
    residual=json.loads((OUT.parent/'forks_dqn_long/confirm.json').read_text())
    ref=[r for r in archive if r['method']=='rule']
    ids=[x['index'] for x in confirmed]
    assert [int(r['index']) for r in ref]==ids==[r['index'] for r in residual]
    methods=[('局部几何规则',ref),('经专项训练的残差 DQN',residual),('直接选点 DQN',confirmed)]
    geometry={int(r['index']):int(r['interior_junction_stations']) for r in read(OUT.parent/'route_geometry.csv')}
    lines=['# 根据双目观测直接选择局部路径点','',
           '最大驱动速度 1.50 mm/s，分叉中心与终点引导，原 12 个局部参考点。随机初始化的 Double DQN 使用最近四次决策的观测，经共享帧编码器和全连接网络输出 12 个动作价值。每帧含相机估计的目标相对方向和距离、团运动、上一控制指令、测量有效性和时间、八向壁距、最多五个粒子的相对位置和速度、两个 9×9 的管腔分割图以及候选位移。推理采用最大 Q 值。', '',
           '实验预先从指定路线取出分叉中心和终点，将坐标量化到两幅相机投影的像素精度，模拟已完成标定。运行时根据相机估计的位置切换当前阶段点。12 个候选位移围绕当前阶段点方向生成，分别为前进、短前进、后退、八个带侧移的前进方向和保持。策略看不到血管图、连续中心线和真实流速。','',
           '训练路线序列、奖励、速度、跟踪器与上一轮一致。直接选点模型随机初始化，起始探索概率为 0.65，随训练下降。上一轮残差模型从已有权重续训，初始探索概率为 0.13。两者各训练 10,000 回合，24,000 次更新，使用同一个训练种子。','',
           f"192 条验证路线选中第 {n:,} 回合。随机初始化、最佳验证和训练终点的安全到达数分别为 {valid[0]['safe']}、{selected['safe']}、{valid[-1]['safe']}。测试面板为之前沿用的 768 条路线。",'',
           '动作选择采用网络输出的 Q 值，规则动作加分为零。训练沿用原有优先经验回放，按回报与时序差分误差抽样。','',
           '|方法|安全到达|触壁|碰粒子|超时|失团|','|---|---:|---:|---:|---:|---:|']
    for label,group in methods:
        safe,coll,timeout,lost=count(group)
        wall=sum(str(r['wall'])=='True' for r in group)
        part=sum(str(r['particle'])=='True' for r in group)
        lines.append(f'|{label}|{safe}/768（{100*safe/768:.2f}%）|{wall}|{part}|{timeout}|{lost}|')
    for label,group in methods[:2]:
        win=sum(a['ending']=='success' and b['ending']!='success' for a,b in zip(confirmed,group))
        loss=sum(a['ending']!='success' and b['ending']=='success' for a,b in zip(confirmed,group))
        lines+=['',f'相对{label}，直接选点模型新增成功 {win} 条，原成功转失败 {loss} 条。']
    lines+=['','|路线|条数|几何规则安全到达|残差 DQN 安全到达|直接 DQN 安全到达|','|---|---:|---:|---:|---:|']
    for flag,label in [(True,'经过内部分叉'),(False,'无内部分叉')]:
        keep=[j for j,i in enumerate(ids) if bool(geometry[i])==flag]
        safe=[sum(group[j]['ending']=='success' for j in keep) for _,group in methods]
        lines.append(f"|{label}|{len(keep)}|{safe[0]}|{safe[1]}|{safe[2]}|")
    hist=np.sum([r['action_counts'] for r in confirmed],axis=0)
    lines+=['',f'测试回合共作出 {int(hist.sum()):,} 次决策。动作计数依次为 {hist.tolist()}。各路线按实际决策数贡献计数。','',
            f'训练终点权重在确认面板的安全到达为 {count(last)[0]}/768。现场阻断几何规则评分与原残差网络，在三条抽样路线复现选中权重的完整记录和动作次数。','',
            f'[选中权重]({path.name}) · [验证曲线](learning_curves.png) · [配对比较](comparison.csv) · [逐路线测试](confirm.json)']
    lines[-1:-1]=[decision_notes(confirmed),'']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,layout='constrained',figsize=(7.6,6.1))
    for k,col in enumerate(('safe','collision')):
        m=[int(r[col]) for r in valid]
        axes[1].plot([int(r['episodes']) for r in valid],m,marker='o',label=('Safe arrival','First collision')[k])
    axes[1].set(xlabel='Training episodes',ylabel='Validation routes / 192')
    axes[1].legend()
    block=200
    axes[0].plot(range(block,10001,block),[count(train[j:j+block])[0]/block for j in range(0,10000,block)])
    axes[0].set(xlabel='Training episodes',ylabel='Training safe arrival rate')
    for ax in axes: ax.grid(alpha=.18)
    fig.savefig(OUT/'learning_curves.png',dpi=150)


if __name__=='__main__':
    main()
