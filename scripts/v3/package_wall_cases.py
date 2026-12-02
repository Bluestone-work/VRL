"""Verify the training archive and plot the original 17 actionable cases in both camera planes."""
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.build_wall_cases import DEST,ORIGINAL,case_key,read,run,case_scene
from scripts.v3.train_wall_policy import mask_features,OBS_SIZE


def main():
    anchors=read(DEST/'train_windows.jsonl')
    panels=json.loads((DEST/'panels.json').read_text())
    seeds=[r['task']['seed'] for rows in panels.values() for r in rows]
    assert len(seeds)==len(set(seeds))
    tasks={r['id']:r for r in panels['train']}
    assert all(a['task'] in tasks and a['split']=='train' for a in anchors)
    data=np.load(DEST/'training_set.npz')
    assert all(len(v)==len(anchors) for v in data.values())
    indices=np.arange(len(anchors))
    chosen=[a['baseline_action'] for a in anchors]
    assert np.array_equal(data['safe'][indices,chosen],[a['safe'] for a in anchors])
    assert np.array_equal(data['arrived'][indices,chosen],[a['success'] for a in anchors])
    outcomes=read(DEST/'action_outcomes.jsonl')
    assert len(outcomes)==len({(r['window'],r['action']) for r in outcomes})==12*len(anchors)
    legacy={case_key(r) for r in read(ORIGINAL/'test_forced_actions.jsonl') if r['kind']=='wall' and r['safe']}
    audited=[i for i,a in enumerate(anchors) if a['position']=='original' and case_key(a) in legacy]
    assert len(audited)==17==len(legacy)
    records=[]
    with PdfPages(DEST/'audited_wall_views.pdf') as pdf:
        for start in range(0,len(audited),4):
            fig,axes=plt.subplots(4,2,figsize=(8,11),layout='constrained')
            for ax in axes.flat:
                ax.set_axis_off()
            for j,i in enumerate(audited[start:start+4]):
                a=anchors[i];safe=np.flatnonzero(data['safe'][i]);old=a['baseline_action']
                assert safe.size and old not in safe
                hist=data['history'][i];masks=data['wall_masks'][i]
                current=[]
                _,_,_,matched_history=run(case_scene(a),a['team'],a['flow'],anchor=a,stop=a['step']+1,flow_trace=current)
                assert np.array_equal(matched_history,hist)
                velocity=current[a['step']]
                flow_speed=np.linalg.norm(velocity)
                moves=hist[-1,OBS_SIZE:].reshape(12,8)[:,:3]
                shape=mask_features(masks,hist)
                projected=np.minimum(shape[:,1:5].min(1),shape[:,12:16].min(1))
                # One camera-only comparator uses largest worst projected clearance; break ties by progress.
                progress=hist[-1,OBS_SIZE:].reshape(12,8)[:,3]
                heuristic=int(np.lexsort((np.arange(12),-progress,-projected))[0])
                best=max(safe,key=lambda k:(projected[k],progress[k]))
                for ax,im,axes_idx,title in zip(axes[j],masks,((0,1),(0,2)),('XY','XZ')):
                    ax.imshow(im,origin='lower',cmap='Greys',vmin=0,vmax=1,extent=(-1.62,1.62,-1.62,1.62))
                    for k in (best,old):
                        dx,dy=moves[k,list(axes_idx)]
                        ax.arrow(0,0,dx,dy,color='#38d0a4' if k==best else '#f29443',
                                 head_width=.075,width=.012,length_includes_head=True,alpha=.85)
                    u,v=.52*velocity[list(axes_idx)]/max(flow_speed,1.e-12)
                    ax.plot(-.98,1.03,'o',ms=2,color='#228ad2')
                    ax.arrow(-.98,1.03,u,v,color='#228ad2',head_width=.07,width=.015,length_includes_head=True)
                    ax.set_title(f"{title}   {a['task'][:6]} / {a['team']} / {a['flow']} / {a['variant']}\n"
                                 f"original {old}    safe alternative {best}    flow {flow_speed:.3f} mm/s",fontsize=8)
                records.append(dict(window=i,task=a['task'],anatomy=tasks[a['task']]['task']['anatomy'],team=a['team'],
                    flow=a['flow'],variant=a['variant'],step=a['step'],original=old,
                    safe_actions=' '.join(map(str,safe)),best_safe_clearance_mm=float(projected[best]),
                    original_clearance_mm=float(projected[old]),clearance_only_action=heuristic,
                    clearance_only_safe=bool(data['safe'][i,heuristic]),
                    flow_x_mm_s=velocity[0],flow_y_mm_s=velocity[1],flow_z_mm_s=velocity[2]))
            fig.suptitle('Orange = original action    Green = safe alternative\nBlue = simulated local flow direction (speed above each view)',fontsize=12)
            pdf.savefig(fig)
            plt.close(fig)
    with (DEST/'original_17.csv').open('w') as f:
        w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)
    (DEST/'train_tasks.json').write_text(json.dumps(panels['train']))
    extra=read(DEST/'approaches.jsonl')
    aux=np.load(DEST/'approaches.npz')
    assert all(r['task'] in tasks for r in extra)
    assert aux['history'].shape[0]==aux['mask_descriptors'].shape[0]==len(extra)
    field_notes='''# 单团特殊场景训练集

`training_set.npz` 与 `train_windows.jsonl` 按行对应，行号从零开始。每行对应同一次局部决策，包含 12 个可选动作的反事实结果。可直接读取：

```python
import json
import numpy as np

data = np.load("training_set.npz")
with open("train_windows.jsonl") as f:
    windows = [json.loads(line) for line in f]
i = 0
print(windows[i]["kind"], windows[i]["baseline_action"])
print(data["history"][i].shape, data["wall_masks"][i].shape)
print(np.flatnonzero(data["safe"][i]))
```

- history 为最近四帧策略输入。每帧前 63 维是局部相机特征与邻团槽（本实验单团），后 96 维是 12 个动作各 8 维的运动与间隙描述。
- wall_masks 为当前决策的 XY 与 XZ 二值管腔轮廓，形状为 [2,81,81]、像素间距 0.04 mm。中心 [40,40] 为双视角估计的团位置，列增加为 +X，行增加分别为 +Y、+Z。仿真给出理想配准投影，不能视作临床原始图像。
- safe、arrived 为全程无接触到靶、到靶布尔值。wall_s、particle_events、time_s 为全程触壁秒数、粒子事件数、计分秒数。失败按原截止时间计。local_wall_s、local_min_gap、progress 为该步起随后 2 秒内（或提前终止）的触壁秒数、最小团表面到壁面间隙（mm）、沿管腔向靶点的净推进（mm）。这些数组的第二维均按动作 0 至 11 排列。每个结果仅改变一次动作，随后由原几何策略续航。没有安全替代动作的窗口也保留。
- 动作编号依次为 0 前进、1 短进、2 后退、3–10 前进加八个横截面偏移、11 保持。当前参考系由目标方向和运输的截面基向量决定。
- train_windows.jsonl 含任务、单团路线、流况、自然或人工粒子布局、决策时刻与序号、原策略动作、原主要事件及前缀摘要。source 字段记录来源。train_tasks.json 保留训练场景定义；original_17.csv 可定位上一轮单动作能够救回的 17 个触壁病例及其全部成功动作。
- approaches.jsonl 与 approaches.npz 为单独的沿途预警样本，采集原策略在安全经过和触壁前的决定，监督标签为随后 2 秒是否发生触壁，仅有实际执行动作的预警标签。NPZ 保存 history 和从两视角轮廓计算的 mask_descriptors。
- original_17.csv 最后三列为决策时团心处的仿真血流速度分量（mm/s），只用来绘图解释。图中蓝色为局部流向投影，大小标在图上；橙色和绿色为两个候选动作的位移指引，实际轨迹由动力学和反馈控制决定。
- 网络输入仅使用局部观测和候选动作信息，仿真物理真值用于标注与诊断。此前研究的部分验证与测试病例已转作训练。分割时必须按场景种子分组，同一病例的不同时刻、粒子布局、流况及 12 个动作不能按独立病例划入两组。独立复测见实验报告。
'''
    (DEST/'DATASET.md').write_text(field_notes)
    with ZipFile(DEST/'single_wall_training.zip','w',compression=ZIP_DEFLATED) as z:
        for name in ('DATASET.md','training_set.npz','train_windows.jsonl','train_tasks.json','original_17.csv','approaches.jsonl','approaches.npz'):
            z.write(DEST/name,name)
    with ZipFile(DEST/'single_wall_training.zip') as z:
        assert z.testzip() is None
    print('verified',len(anchors),'windows',len(outcomes),'outcomes',flush=True)


if __name__=='__main__':
    main()
