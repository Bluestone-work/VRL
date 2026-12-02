# 单团特殊场景训练集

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
