"""Paired evaluation of four matched stereo/flow policies, including route 280650."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.train_biplane_forks import OUT as PREVIOUS, SEED, route_key, run_case, exp

ROOT=PREVIOUS.parent
OUT=ROOT/'center_camera_factorial'
NAMES=('共同基线','仅双目 CNN','仅流动预测','双目 CNN＋流动预测')


def lines_table(head,rows):
    return ['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+[
        '|'+'|'.join(map(str,row))+'|' for row in rows]


def read(path):
    return json.loads(path.read_text())


def results():
    OUT.mkdir(exist_ok=True)
    panels=read(exp.OUT/'panels.json')
    test=panels['confirm']; valid=panels['validation']
    assert len(test)==768 and len(valid)==192
    held={route_key(r) for r in test+valid}
    heldseed={r['scene_seed'] for r in test+valid}
    assert len(held)==len(heldseed)==960
    with (ROOT/'route_geometry.csv').open() as f:
        geo={int(r['index']):int(r['interior_junction_stations']) for r in csv.DictReader(f)}
    train_schedule=None
    rows_by_arm=[]; summary=[]; curves=[]; case05=[]; model_links=[]
    for arm,name in zip(exp.centered.ARMS,NAMES):
        folder=ROOT/('forks_dqn_'+arm)
        proto=read(folder/'protocol.json')
        assert proto['training_seed']==SEED and proto['budget']==10000 and proto['locked_hold']
        batches=[r for f in sorted((folder/'batches').glob('*.json')) for r in read(f)]
        keys=[(r['index'],r['scene_seed'],route_key(r),r['flow']) for r in batches]
        assert len(keys)==len(set(k[0] for k in keys))==10000
        assert all(k[2] not in held and k[1] not in heldseed for k in keys)
        if train_schedule is None: train_schedule=keys
        else: assert keys==train_schedule
        with (folder/'validation.csv').open() as f: curve=list(csv.DictReader(f))
        assert [int(r['episodes']) for r in curve]==list(range(0,10001,1000))
        best=max(curve[1:],key=lambda r:(int(r['safe']),-int(r['collision']),-float(r['mean_scored_s']),-int(r['episodes'])))
        sel=read(folder/'selection.json')
        assert int(best['episodes'])==sel['episodes']
        models=folder/f"{arm}_forks_{sel['episodes']}.pt"
        model_links.append(f'[{name}](../{folder.name}/{models.name})')
        rows=read(folder/'confirm.json');rows_by_arm.append(rows)
        assert len(rows)==len(test) and all(all(r[k]==v for k,v in case.items()) for r,case in zip(rows,test))
        assert all(sum(r['action_counts'])==r['decisions'] and r['central_s']<=r['elapsed_s']+1e-7 and
                   r['upstream_s']<=r['elapsed_s']+1e-7 for r in rows+batches)
        curves.append([int(r['safe']) for r in curve])
        sample=next(r for r in rows if r['index']==280650)
        rep,_=run_case((arm,280650,'test',str(models),0.,0))
        assert rep==sample
        data=dict(method=name,episode=sel['episodes'],validation_safe=sel['safe'],
                  safe=sum(r['ending']=='success' for r in rows),wall=sum(r['wall'] for r in rows),
                  particle=sum(r['particle'] for r in rows),collision=sum(r['ending']=='collision' for r in rows),
                  timeout=sum(r['ending']=='timeout' for r in rows),lost=sum(r['ending']=='lost' for r in rows),
                  central_fraction=sum(r['central_s'] for r in rows)/sum(r['elapsed_s'] for r in rows),
                  mean_min_gap_mm=np.mean([max(0.,r['min_gap_mm']) for r in rows]),
                  median_min_gap_mm=np.median([max(0.,r['min_gap_mm']) for r in rows]),
                  net_upstream_mm_s=sum(r['upstream_progress_mm'] for r in rows)/sum(r['upstream_s'] for r in rows),
                  mean_remaining_mm=np.mean([r['final_route_mm'] for r in rows]),
                  forks_safe=sum(geo[r['index']]>0 and r['ending']=='success' for r in rows),
                  hold_fraction=sum(r['action_counts'][-1] for r in rows)/sum(r['decisions'] for r in rows))
        assert data['safe']+data['collision']+data['timeout']+data['lost']==768
        summary.append(data)
        case05.append(dict(method=name,ending=sample['ending'],elapsed_s=sample['elapsed_s'],final_mm=sample['final_route_mm'],
                           held=sample['action_counts'][-1],decisions=sample['decisions'],max_hold_shift_mm=sample['hold_drift_mm']))
    exp.table(OUT/'summary.csv',summary); exp.table(OUT/'case05.csv',case05)
    pairs=[]
    for j,k in ((0,1),(0,2),(0,3),(1,3),(2,3)):
        gains=sum(a['ending']!='success' and b['ending']=='success' for a,b in zip(rows_by_arm[j],rows_by_arm[k]))
        losses=sum(a['ending']=='success' and b['ending']!='success' for a,b in zip(rows_by_arm[j],rows_by_arm[k]))
        pairs.append(dict(reference=NAMES[j],arm=NAMES[k],gains=gains,losses=losses,delta_pp=100*(gains-losses)/768,
                          p=binomtest(gains,gains+losses).pvalue if gains+losses else 1.))
    exp.table(OUT/'paired.csv',pairs)
    names=['相机输入为同一场景的正交 XY/XZ 双目仿真观测。四组从随机初始权重训练 10,000 回合及 24,000 次更新，训练种子 11301，逐回合路线、血流、探索率和优先回放一致。每 1,000 回合用固定 192 条路线验证，以安全到达数优先选型，最终评估此前沿用的 768 条测试路线。训练与评估的路线和场景种子隔离。每组只训练一个种子。',
           '四组均使用 1.50 mm/s 驱动上限，沿用当前分叉中心与终点标定、原 12 个候选动作。连续保持冻结第一次选取的参考点，切换阶段或动作后重新建锚。沿血管进度与原有近壁、接触、失败奖励保留，新增按时间计的居中损失 max(0, (r/R−0.5)/0.5)²。在距分叉或大于 35° 的急弯 0.75 mm 内，该项乘以 0.25。区域半径和权重是本次固定的实验参数。',
           '共同基线使用原双目分割特征与直接 Q 值。CNN 组增加两幅标定的 27×27 灰度与分割图，使用共享卷积权重，结合最近四次决策。投影方向、横向偏移、两侧壁隙与可靠性用图像估计值提供辅助监督，损失权重为 0.1。长度均按相机标定换算，局部窗口约 3.2 mm。',
           '流动组优先取可匹配的被动粒子示踪速度，缺少匹配时取两次有效曝光之间的团位移速度减去同期平均名义驱动。结合置信度和固定位置跟踪器，对 12 个候选分别推演 0.5 s，输入朝阶段点的位移、 投影横向偏移及路径最小投影间隙。推演使用短时恒定流速，驱动响应沿用共同名义增益。分叉处图像重叠及实际驱动误差会影响估计。物理真值仅用于训练奖励、离线评估和仿真。']
    txt=['# 基于双目 CNN 与局部流动预测的直接选点 DQN','']+sum(([p,''] for p in names),[])
    txt+=lines_table(['方法','选型回合','验证成功 /192','安全到达 /768','碰撞','触壁','碰粒子','超时','出界'],[
        [r['method'],r['episode'],r['validation_safe'],f"{r['safe']}（{r['safe']/768:.2%}）",r['collision'],r['wall'],r['particle'],r['timeout'],r['lost']] for r in summary])
    txt+=['','首次碰撞结束。触壁与碰粒子在同一步可能重合。','']
    txt+=lines_table(['方法','中央时间比例','逐路线最小壁隙均值 /mm','逐路线最小壁隙中位数 /mm','逆流段净进度 /mm/s','保持动作比例'],[
        [r['method'],f"{r['central_fraction']:.2%}",f"{r['mean_min_gap_mm']:.3f}",f"{r['median_min_gap_mm']:.3f}",f"{r['net_upstream_mm_s']:.3f}",f"{r['hold_fraction']:.2%}"] for r in summary])
    txt+=['','中央比例按全体回合实际经历时间加权，r/R ≤ 0.50 算中央区域。壁隙为团表面到管壁的距离。逆流区段按动作前局部流向背离沿图通往终点的方向识别，净进度为这些区段沿血管剩余距离的净减少量除以经历时间。三项均受策略提前终止及其访问位置影响。','']
    txt+=lines_table(['参照','方法','新增成功','成功转失败','净变化百分点','配对 p（未校正）'],[
        [r['reference'],r['arm'],r['gains'],r['losses'],f"{r['delta_pp']:+.2f}",f"{r['p']:.4g}"] for r in pairs])
    txt+=['','## 分叉与流况分组','']
    txt+=lines_table(['路线组','路线数',*NAMES],[[label,sum(pred(r) for r in test),*[sum(pred(r) and r['ending']=='success' for r in rows) for rows in rows_by_arm]]
         for label,pred in [('无内部分叉',lambda r:geo[r['index']]==0),('含内部分叉',lambda r:geo[r['index']]>0)]+[(k,lambda r,k=k:r['flow']==k) for k in ('weak','strong','jump','pulse')]])
    txt+=['','## 05 号肾动脉路线 280650','',
          '旧直接 DQN 10.2 s 从 109 出界，保持 20/21 次。下表四组为本轮重新训练后实际重复回放结果。','']
    txt+=lines_table(['方法','结局','实际耗时 /s','末端剩余 /mm','保持 / 决策'],[[r['method'],{'success':'到达','collision':'碰撞','lost':'出界','timeout':'超时'}[r['ending']],f"{r['elapsed_s']:.2f}",f"{r['final_mm']:.2f}",f"{r['held']}/{r['decisions']}"] for r in case05])
    txt+=['','选中权重　'+' · '.join(model_links),'','[验证曲线](validation.png) · [汇总表](summary.csv) · [配对检验](paired.csv)']
    exp.save_text(OUT/'REPORT.md','\n'.join(txt)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained')
    for data,label in zip(curves,['Matched baseline','Stereo CNN','Flow prediction','CNN + flow']):
        ax.plot(range(0,10001,1000),data,'o-',label=label)
    ax.set(xlabel='Training episodes',ylabel='Safe validation arrivals / 192')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'validation.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    exp.torch.set_num_threads(1)
    results()
