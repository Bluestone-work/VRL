"""Report the two prespecified comparison families for camera motion history and symmetry."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_camera_history as evaluate

hist,cam,exp,OUT=evaluate.hist,evaluate.cam,evaluate.exp,evaluate.OUT


def plot(contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
    fig,ax=plt.subplots(figsize=(8.3,3.2),layout='constrained')
    for i,(name,r) in enumerate(contrasts):
        lo,hi=r['ci95_pp']
        ax.plot([lo,hi],[i,i],lw=2,color='#537882')
        ax.scatter(r['pp'],i,s=34,color='#0b5860',zorder=2)
        ax.annotate(f"{r['pp']:+.2f}",(hi,i),xytext=(6,0),textcoords='offset points',va='center')
    ax.axvline(0.,color='#9a9a9a',lw=1)
    ax.set_yticks(np.arange(len(contrasts)),[label for label,_ in contrasts])
    ax.set_xlabel('安全到靶率差，百分点（配对路线重采样 95% 区间）')
    ax.invert_yaxis()
    ax.spines[['top','right']].set_visible(False)
    ax.margins(x=.19,y=.2)
    fig.savefig(OUT/'paired_gain.png',dpi=165)
    plt.close(fig)


def finalize():
    main=exp.load(OUT/'summary.json')
    sym=exp.load(OUT/'symmetry_results.json')
    lock=exp.load(OUT/'selection.json')
    sym_lock=exp.load(OUT/'symmetry_selection.json')
    panel=exp.load(OUT/'cohorts.json')['test']
    names={'parent':'上轮单帧模型','single':'本轮单帧','history':'本轮三帧','sym_parent':'上轮模型加对称平均',
           'sym_selected':'验证选出的对称平均策略'}
    mapping=dict(parent='parent',single=lock['control'],history=lock['selected'],sym_parent='sym_parent',
                 sym_selected='sym_'+sym_lock['selected'])
    if any(cam.digest(OUT/(k+'.pt'))!=sha for k,sha in lock['hashes'].items()):
        raise ValueError('Checkpoint changed after validation')
    if cam.digest(hist.PARENT)!=lock['parent_sha256'] or cam.digest(OUT/'cohorts.json')!=lock['cohort_sha256']:
        raise ValueError('Parent model or panel changed')
    data={k:exp.load(OUT/'test'/(f+'.json')) for k,f in mapping.items()}
    for k,data_rows in data.items():
        if any(any(p[t]!=r[t] for t in exp.ID) for p,r in zip(panel,data_rows,strict=True)):
            raise ValueError('Panel or ordering mismatch for '+k)
    comparisons=[('三帧对上轮',main['primary']),('本轮单帧对上轮',main['single_vs_parent']),
                 ('三帧对本轮单帧',main['history_vs_single']),('对称平均策略对上轮',sym['symmetry_selected'])]
    plot(comparisons)
    with (OUT/'paired_cases.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow([*exp.ID,*data])
        for i,r in enumerate(panel):
            w.writerow([*(r[k] for k in exp.ID),*(rows[i]['ending'] for rows in data.values())])
    r=main['primary']
    lines=['# 双目血管导航的进一步优化','',
           f"主比较在 {r['n']} 条新路线完成。上轮单帧模型安全到靶 {r['before']} 条，验证选出的三帧策略安全到靶 {r['safe']} 条。"
           f"配对变化为 {r['pp']:+.2f} 个百分点，救回 {r['rescues']} 条，损失 {r['losses']} 条。",'',
           '| 768 条独立测试路线 | 安全到靶 | 碰撞 | 超时 | 出界 | 救回上轮失败 / 丢失上轮成功 |',
           '|---|---:|---:|---:|---:|---:|']
    for k,rr in data.items():
        metrics=exp.metrics(data['parent'],rr)
        lines.append(f"| {names[k]} | {metrics['safe']} | {metrics['collision']} | {metrics['timeout']} | {metrics['lost']} | {metrics['rescues']} / {metrics['losses']} |")
    lines+=['','| 对照 | 增益（百分点） | 配对 95% 区间 | 双侧 McNemar p |','|---|---:|---:|---:|']
    for label,m in comparisons:
        lo,hi=m['ci95_pp']
        lines.append(f"| {label} | {m['pp']:+.2f} | {lo:+.2f} 至 {hi:+.2f} | {m['mcnemar_p']:.4g} |")
    lines+=['',f"将预设三帧比较与补充的对称平均比较作为两项检验一起做 Holm 校正，p 值分别为 "
            f"{sym['three_frames']['holm_p']:.4g} 和 {sym['symmetry_selected']['holm_p']:.4g}。"
            f"单帧是与三帧在同一训练阶段、用相同样本和损失训练的消融。对称平均使用 {sym_lock['selected']} 的冻结权重，"
            '每次决策需要 16 次前向预测，在同一个批次执行。','',
            '![配对增益与不确定性](paired_gain.png)','',
            '## 方法属于哪一类','',
            '卷积神经网络（CNN）是深度学习模型。它接收带噪双目图像的局部分割图、稀疏分叉目标和运动观测，输出三维局部参考位移的修正量，在原有底层伺服上执行。'
            '训练采用基于模型的直接策略优化，也可描述为短时域、可微模型驱动的策略学习。把网络动作代入可微的近似运动方程，根据预计前进距离、管壁间隙和粒子距离求回报，再反向传播到策略网络。'
            '执行时仅使用相机与已发控制信息。训练时使用仿真几何、真实流量和执行器增益评估回报。'
            '本轮没有专家动作示范，也没有 PPO 的策略比值更新、DQN 的 Q 学习或以完整回合为目标的策略梯度。','',
            '## 实验设置','',
            f"- 三帧模型以冻结的上轮 model_3 初始化，新加入历史通道的初始权重为零。使用当前和前两次决策的双目分割图、相机估计位移和既往参考位移。三轮共采集 {sum(n for _,n in hist.STAGES)} 个训练场景。"
            '训练同时改变图像轴和相应三维矢量以扩充数据。0.2、0.5、0.9 秒时评估代价，跨过 0.5 秒的预测暂时延续当前参考方向。',
            '- 注册的主终点为首次接触前安全到靶。新旧模型同时保持 1.50 mm/s 驱动上限、0.5 秒名义决策间隔、相同相机成像和稀疏分叉标记。'
            '256 条验证路线用于选点，按救回数减 1.5 倍丢失数取最大值，平分时优先减少丢失。冻结后在另一批 768 条测试路线上逐条配对。',
            '- 确认集排除了历史清单中重复的解剖—起终点组合和场景种子。九种解剖模板来自同一仿真系统。使用一组新的网络训练种子。区间来自 50,000 次配对路线重采样。',
            '- 本轮单帧对上轮的差异合并了新训练轨迹、坐标增强、继续训练和代价函数修改，无法分配给其中某一个因素。','',
            '[冻结权重和验证结果](selection.json) · [训练协议](protocol.json) · [逐路线明细](paired_cases.csv) · [主比较与分血流统计](summary.json) · [对称平均统计](symmetry_results.json)']
    route_dir=OUT/'route_reward'
    if (route_dir/'summary.json').exists():
        score=exp.load(route_dir/'summary.json')
        choice=exp.load(route_dir/'selection.json')
        filename=choice['selected']
        route_rows=exp.load(route_dir/'new_routes.json')
        old=exp.load(route_dir/'test/model_3.json')
        learned=exp.load(route_dir/'test'/(filename+'.json'))
        assert cam.digest(route_dir/(filename+'.pt'))==choice['weight_sha256']
        assert cam.digest(route_dir/'new_routes.json')==choice['cohort_sha256']
        assert score==evaluate.paired(old,learned)
        assert all(all(r[k]==p[k] for k in exp.ID) for r,p in zip(learned,route_rows,strict=True))
        for key in hist.run.panels.KEY:
            ids={key(r) for r in route_rows}
            assert len(ids)==768 and not ids.intersection(key(r) for r in panel)
            for p in [*OUT.glob('states_*.json'),*cam.OUT.glob('model_data_*.json')]:
                assert not ids.intersection(key(r) for r in exp.load(p))
        old_metrics=exp.metrics(old,old)
        losses=score['losses']
        kept=score['retained']
        with (route_dir/'paired_cases.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow([*exp.ID,'parent','candidate','parent_elapsed_s','candidate_elapsed_s'])
            for a,b in zip(old,learned,strict=True):
                writer.writerow([*(a[k] for k in exp.ID),a['ending'],b['ending'],a['actual_s'],b['actual_s']])
        lines+=['','## 单帧模型的前进回报','',
                '根据三帧候选在验证集上的表现，另试沿目标管段向前 0.70 mm 的位置作为训练回报参照。'
                '梯度通过五个运动模型步回传，输入及网络结构与原模型相同，使用 3456 个新旧训练场景。训练阶段用仿真几何定义回报，没有专家动作标签。'
                '这一分支独立于首批测试选型，重新登记 768 条全新路线，在其上配对重跑原模型。','',
                f"上轮模型到靶 {score['before']}/768，新模型 {score['safe']}/768；救回 {score['rescues']} 条，丢失 {score['losses']} 条。"
                f"配对成功率差 {score['pp']:+.2f} 个百分点，95% 区间 {score['ci95_pp'][0]:+.2f} 至 {score['ci95_pp'][1]:+.2f}，"
                f"双侧 p 值 {score['mcnemar_p']:.4g}。碰撞从 {old_metrics['collision']} 次降至 {score['collision']} 次，"
                f"超时从 {old_metrics['timeout']} 次变为 {score['timeout']} 次。原成功路线中保留 {kept} 条，损失 {losses} 条。"
                f"两者均到靶的路线上，新模型实际到达时间平均变化 {score['common_time_change_s']:+.2f} 秒。",'',
                f"[协议](route_reward/protocol.json) · [选型](route_reward/selection.json) · "
                f"[配对统计](route_reward/summary.json) · [逐路线明细](route_reward/paired_cases.csv) · [冻结权重](route_reward/{filename}.pt)"]
    gate_dir=OUT/'flow_options'
    if (gate_dir/'selection.json').exists():
        option=exp.load(gate_dir/'selection.json')
        val=option['validation'][str(option['margin'])]
        orig=option['fixed'][0]['safe']
        lines+=['','## 基于实际回合回报的学习','',
                f"额外的选项级蒙特卡洛强化学习使用 384 条训练路线，在同一条路线上分别执行 4 种漂移补偿选项，"
                '按终点是否安全到达为相机特征相近的训练样本估算选项价值。部署时在首次满足采样条件后选择一次。'
                f"在 256 条验证路线上，原模型到靶 {orig} 条，学习选项到靶 {val['safe']} 条，救回 {val['rescues']} 条，损失 {val['losses']} 条。"]
        if (gate_dir/'test_summary.json').exists():
            g=exp.load(gate_dir/'test_summary.json')
            lines+=['',f"在首批独立 768 条路线的补充比较中，该策略到靶 {g['safe']} 条，对照为 {g['before']} 条；"
                    f"净差 {g['pp']:+.2f} 个百分点，双侧配对 p 值 {g['mcnemar_p']:.4g}。"]
        else:
            lines+=['','根据预设保留标准，这一分支在验证阶段结束。']
        lines+=['','[蒙特卡洛训练设置](flow_options/protocol.json) · [验证与保留决定](flow_options/selection.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    finalize()
