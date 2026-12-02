"""Check the observation boundary and reproduce sample results. Run after evaluate.py."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from marl.v3 import biplane_lumen as camera
from scripts.v3 import overnight_intervention_dqn as exp

out=Path(__file__).resolve().parent
cases=json.loads((exp.OUT/'panels.json').read_text())['confirm']
stored={(int(r['index']),r['method'],r['guidance']):r for r in csv.DictReader((out/'paired_routes.csv').open())}
torch.set_num_threads(1)
meta=[]
for case in cases:
    row,team,_=exp.nav.random_route(case['index'],'test')
    i=int(team[-1])
    graph=exp.nav.scene_graph(json.dumps(row['task'],sort_keys=True))[1]
    intermediates=len(row['keys'][i])-2
    forks=sum(graph.degree[node]>=3 for node in row['paths'][i][1:-1])
    meta.append(dict(index=case['index'],intermediate_points=intermediates,interior_junction_stations=forks))
    if intermediates==0:
        for method in ('rule','optical','risk_aware'):
            a,b=(stored[case['index'],method,tag] for tag in ('target','waypoints'))
            assert all(a[k]==b[k] for k in ('ending','time_s','decisions','changes','wall','particle'))

# These traps must stay unreachable in target-only inference.
def forbidden(*args,**kwargs):
    raise AssertionError('Map-matching or ideal wall-mask feature access in the camera comparison')
camera.BiplaneLumenCamera._match_frame=forbidden
camera.ProjectedLumen.rays=forbidden
camera.ProjectedLumen.local_masks=forbidden
original=exp.nav.random_route
def without_route_keys(j,split):
    row,team,flow=original(j,split)
    return {k:v for k,v in row.items() if k!='keys'},team,flow
exp.nav.random_route=without_route_keys
weights=json.loads((exp.OUT/'selection.json').read_text())
for case in (cases[0],cases[2],cases[17]):
    for method in ('rule','optical','risk_aware'):
        net='' if method=='rule' else str(exp.OUT/f'{method}_{weights[method]}.pt')
        row,_=exp.rollout((method,case['index'],'test',net,0.,0),active_speed_mm_s=1.5,image_guidance='target')
        archived=stored[case['index'],method,'target']
        assert row['ending']==archived['ending'] and row['time_s']==float(archived['time_s'])
        assert row['decisions']==int(archived['decisions']) and row['changes']==int(archived['changes'])
exp.table(out/'route_geometry.csv',meta)
print('9 privileged-input trap replays matched. Routes with no intermediate guide:',sum(r['intermediate_points']==0 for r in meta))

from collections import Counter
from scipy.stats import binomtest
summary=[]
for arm in ('rule','optical','risk_aware'):
    for label,subset in (
        ('all', meta),
        ('no_intermediate_guide',[r for r in meta if not r['intermediate_points']]),
        ('with_intermediate_guide',[r for r in meta if r['intermediate_points']]),
        ('interior_junction',[r for r in meta if r['interior_junction_stations']]),
        ('no_interior_junction',[r for r in meta if not r['interior_junction_stations']])):
        if not subset: continue
        pairs=[(stored[r['index'],arm,'target'],stored[r['index'],arm,'waypoints']) for r in subset]
        n=len(pairs)
        wins=sum(a['ending']!='success' and b['ending']=='success' for a,b in pairs)
        losses=sum(a['ending']=='success' and b['ending']!='success' for a,b in pairs)
        def counts(rows):
            return Counter(('wall' if r['wall']=='True' else 'particle') if r['ending']=='collision' else r['ending'] for r in rows)
        a,b=(counts(v) for v in zip(*pairs))
        summary.append(dict(method=arm,subset=label,routes=n,target_safe=a['success'],waypoints_safe=b['success'],
            gain_pp=100*(wins-losses)/n,rescued=wins,sacrificed=losses,
            target_wall=a['wall'],waypoints_wall=b['wall'],target_particle=a['particle'],waypoints_particle=b['particle'],
            target_timeout=a['timeout'],waypoints_timeout=b['timeout'],target_lost=a['lost'],waypoints_lost=b['lost'],
            exact_mcnemar_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.))
exp.table(out/'guidance_comparison.csv',summary)
for row in summary:
    if row['method']=='rule' or row['subset']=='all': print(row)

names={'rule':'局部几何规则','optical':'视觉残差 DQN','risk_aware':'风险加权 DQN'}
lines=['# 双目视觉下的中心线阶段点对照','',
       '三种方法分别在同一批 768 条单团预留路线上测试。最大驱动速度 1.50 mm/s，动作接口、跟踪器、物理时限、血流和场景种子按路线配对。两份 DQN 沿用第 10,000 和第 1,000 回合的既有权重。首次碰壁或接触动态粒子即结束。','',
       '靶点作为任务输入，以已标定的 XY、XZ 投影坐标提供。仿真将给定靶点投影并以 0.02 mm 像素取整，两组使用同一标注。靶点组朝最终目标生成候选动作。阶段点组额外获得已知三维血管图生成、以同一像素分辨率量化的中间引导点。','',
       '初始定位使用覆盖模型的粗分辨率双视角概览。运行时使用带对比度、模糊、读出噪声和散粒噪声的 3.2 mm 局部视野。团位置与粒子来自两幅图的检测和匹配，速度由历史观测估计。对同一时间戳的两幅灰度图做平滑和阈值分割，得到八向投影壁距；两种 DQN 还读取这对分割轮廓。相机时延为一个控制步。图像生成使用仿体几何，物理真值用于仿真与计分。','',
       '| 方法 | 仅给靶点 | 另给阶段点 | 增益（百分点） | 新增成功 / 原成功变失败 |',
       '|---|---:|---:|---:|---:|']
for r in summary:
    if r['subset']=='all':
        lines.append(f"| {names[r['method']]} | {r['target_safe']}/768（{100*r['target_safe']/768:.2f}%） | {r['waypoints_safe']}/768（{100*r['waypoints_safe']/768:.2f}%） | {r['gain_pp']:.2f} | {r['rescued']} / {r['sacrificed']} |")
lines+=['',f"共 {sum(r['intermediate_points']==0 for r in meta)} 条路线没有中间阶段点。三种方法在这些路线上的终止类型、计分时间、壁碰撞与粒子标记、决策次数和偏离规则次数逐条一致。另抽三条路线，对三种方法分别移除路线阶段点数据，并禁止读取地图匹配与理想轮廓特征，9 次靶点组复验均重现原结果。",'',
        '这组实验度量现有控制器对中间引导点的依赖。双目场景为合成投影，靶点事先给定，靶点组没有训练在线建图或探索策略。两组结果都不能直接估计真实相机上的成功率。','',
        '[逐路线结果](paired_routes.csv) · [分组和失败类型](guidance_comparison.csv) · [双目帧和轨迹示例](example_280004.png)']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
