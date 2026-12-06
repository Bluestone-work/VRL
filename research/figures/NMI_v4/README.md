# NMI 图集 v4（主基调：多磁颗粒团血管导航与递药的分层规划）

生成命令：`python scripts/make_nmi_figures_v4.py --out ~/桌面/VRL_NMI_figures_v4`
（仓库 `~/桌面/vascular_marl_local.tar.`，解释器 `/home/wj/miniconda3/envs/v/bin/python`）

每张图输出 `figN.pdf / .svg / .png`、`figN_caption.txt`（图注）以及面板数据的 `.csv`。
**所有数字都来自 `research/NMI_V3/` 下的结果文件；没有占位数据，没有体外实验图。**

## 主线

高层规划把血管拓扑读成站点图，用图搜索决定**用几个磁颗粒团**、**在哪里释放**、**谁去哪个靶点**、**按什么顺序释放**；
局部层负责在血流扰动和拓扑约束下让各团保持在 d_safe = 2 mm 之外，避免磁场相互影响。
四项指标：导航安全性（无壁接触的成功）、导航成功率、递药效率（最后到达时间）、交互冲突率。

## 六张图

| 图 | 标题 | 支撑的主张 | 数据来源 |
|---|---|---|---|
| Fig. 1 | Hierarchical navigation of multiple magnetic clusters in a vascular tree | 问题设定：拓扑图、规划器输出、实测的团间距被血流和共享走廊压到阈值内、四项指标定义 | `CONFIGURATION_RESULTS/test_runs.jsonl` + 单次重放轨迹（面板 c 的 CSV 同时输出） |
| Fig. 2 | The global layer decides how many clusters to deploy | 图搜索自主选 N*（1:45, 2:42, 3:25, 4:8），与精确搜索在 98.3% 任务上同解、代价差 100% 落在 5% 内；自适应 N 用更少的团与团·秒 | `CONFIGURATION_RESULTS/test_summary.json` |
| Fig. 3 | What graph-based configuration buys on the four navigation metrics | 四项指标 9 臂对比 + 预注册 H1–H4 配对效应（全部 PASS，相对固定 N=3 根部释放） | 同上 |
| Fig. 4 | Interaction conflicts are removed by the global layer, not by execution-time coordination | 释放点优化把有违规任务从 25/120 降到 0/120；在规划器自己的配置上十个协调臂全部零冲突；固定根部释放下只有间距门起作用（McNemar p=0.041，但注册区间含零） | `CONFIGURATION_RESULTS` + `COORDINATION_RESULTS/test_summary.json` |
| Fig. 5 | The local spacing rule: what it has to do and what breaks without each guard | 规则的三条带与 7 次迭代；首版设计在共享走廊上活锁（成功率 64→27%，任务被钉在截止时间）；冻结设计与三个单因素消融在冻结测试集上的对比 | `COORDINATION_RESULTS/validation_pilot*.jsonl` + `test_summary.json` |
| Fig. 6 | Evidence status of the hierarchy | 逐层 × 四指标的结论矩阵、全部预注册假设与判定、哪些量是假设而非测量、哪些尚未建立 | `EXPERIMENT_PLAN.md`、两份 `test_summary.json`、`configs/v3/assumptions.json` |

## 必须一起带出去的限制（图 6 已画明）

* **局部 RL 尚未训练**：策略与接口已建好并通过两项门槛测试（一套参数跑 N=1..4；固定选经典候选时与 pursuit 逐项一致），但没有任何训练或对比结果。图集中所有结果用的都是规则型局部控制器（pursuit + 安全层）。
* **协调层收益未被证实**：在常规固定配置上逐任务显著（p=0.041），但按注册的「先重采样解剖体」自助区间含零；在规划器自己的配置上根本没有冲突可消除。
* **没有磁学依据**：2 mm 阈值能否避免干涉、磁团能否被原地保持，都是假设；无平台数据，只有协议。
* **递药只用到达作为代理**：释放、剂量、溶解均未建模。
