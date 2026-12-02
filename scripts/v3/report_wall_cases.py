"""Summarize gains, regressions and case coverage without treating related layouts as independent."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.build_wall_cases import DEST, ORIGINAL, read, case_key


def csvrows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def lookup(rows,mode,phase,subset):
    return next(r for r in rows if (r['version'],r['phase'],r['subset'])==(mode,phase,subset))


def main():
    lock=json.loads((DEST/'selected.json').read_text())
    best=lock['version']
    m=csvrows(DEST/'test_metrics.csv')
    val=csvrows(DEST/'validation_metrics.csv')
    anchors=read(DEST/'train_windows.jsonl')
    enc=read(DEST/'train_anchors.jsonl')
    approaches=read(DEST/'approaches.jsonl')
    sources=Counter(a['kind'] for a in anchors)
    interventions=read(DEST/'test_policy_runs.jsonl')
    cases=read(DEST/'test_anchors.jsonl')
    original=csvrows(DEST/'original_17.csv')
    forced=read(DEST/'independent_wall_actions.jsonl')
    assert len(forced)==len({(case_key(r),r['action']) for r in forced})==12*sum(a['kind']=='wall' for a in cases)
    possible={case_key(r) for r in forced if r['safe']}
    actual=[r for r in interventions if r['version']==best and r['phase']=='release']
    old={case_key(r):r for r in interventions if r['version']=='previous' and r['phase']=='release'}
    old07={case_key(r):r for r in interventions if r['version']=='previous' and r['phase']=='matched'}
    matched=[r for r in interventions if r['version']==best and r['phase']=='matched']
    possible_actions={(case_key(r),r['action']) for r in forced if r['safe']}
    rescuable_runs=[r for r in matched if case_key(r) in possible]
    first_safe=sum((case_key(r),r['first_decision']['action']) in possible_actions for r in rescuable_runs)
    reasons=Counter(r['first_decision']['reason'] for r in rescuable_runs)
    reason_names={'previous':'沿用上轮模块的干预','spacing':'距上次干预太近','visibility':'相机观测不全',
                  'low_predicted_risk':'估计原动作触壁概率低于 0.30','no_lower_risk':'没有风险降幅达标的动作',
                  'insufficient_benefit':'替代动作的预计收益未达阈值','wall_intervention':'壁面模型改选动作'}
    reason_summary='、'.join(f'{reason_names[k]} {v} 次' for k,v in reasons.most_common())
    panels=json.loads((DEST/'panels.json').read_text())
    routes=lambda group:len({(r['task'],r['team']) for r in group})
    train_tasks={task['id']:task for task in panels['train']}
    wall_anchors=[a for a in enc if a['kind']=='wall']
    wall_paths={(train_tasks[a['task']]['task']['anatomy'],tuple(train_tasks[a['task']]['paths'][int(a['team'][-1])]))
                for a in wall_anchors}
    training_paths={(task['task']['anatomy'],tuple(path)) for task in panels['train'] for path in task['paths']}
    known_test_routes={(task['id'],f'single{i}') for task in panels['test'] for i,path in enumerate(task['paths'])
                       if (task['task']['anatomy'],tuple(path)) in training_paths}
    novel_route_runs=[r for r in actual if (r['task'],r['team']) not in known_test_routes]
    safe_actions=np.load(DEST/'training_set.npz')['safe']
    wall_options=defaultdict(dict)
    for i,anchor in enumerate(anchors):
        if anchor['kind']=='wall':
            wall_options[case_key(anchor)][anchor['position']]=bool(safe_actions[i].any())
    recoverable={k for k,options in wall_options.items() if any(options.values())}
    gained=[r for r in actual if r['safe'] and not old[case_key(r)]['safe']]
    harmed=[r for r in actual if not r['safe'] and old[case_key(r)]['safe']]
    new_misses=[r for r in actual if not r['success'] and old[case_key(r)]['success']]
    new_arrivals=[r for r in actual if r['success'] and not old[case_key(r)]['success']]
    # Paired nonparametric interval, resampling whole scenario seeds.
    counts=defaultdict(list)
    for r in actual:
        counts[r['task']].append(int(r['safe'])-int(old[case_key(r)]['safe']))
    keys=sorted(counts)
    pick=np.random.default_rng(530).integers(len(keys),size=(5000,len(keys)))
    den=np.array([len(counts[k]) for k in keys]);num=np.array([sum(counts[k]) for k in keys])
    lo,hi=np.percentile(100*num[pick].sum(1)/den[pick].sum(1),[2.5,97.5])
    names={'previous':'上轮已冻结策略','small_masks':'小训练集＋局部轮廓','expanded_rays':'扩充训练集＋原壁距射线','expanded_masks':'扩充训练集＋局部轮廓'}
    doc=['# 单团特殊场景训练集与独立复测','','## 训练集','','[可复用训练包](single_wall_training.zip) · [字段说明](DATASET.md) · [此前 17 个可救回病例清单](original_17.csv) · [17 个病例俯视与侧视](audited_wall_views.pdf)','',
        f"从 {len(panels['train'])} 个训练场景筛查 {len(enc)} 个回合。共 {len(wall_anchors)} 个首次触壁回合，涉及 {routes(wall_anchors)} 个场景与路线组合，按解剖模型和节点序列去重后为 {len(wall_paths)} 条路径。采集 {len(anchors)} 个决策窗口，其中首次触壁前 {sources['wall']} 个、安全无事件 {sources['clean']} 个、近粒子 {sources['particle_near']} 个、粒子碰撞 {sources['particle_contact']} 个、逆流倒退 {sources['backslip']} 个。同一轨迹的不同时刻和流况为相关样本。",
        '',f"每个窗口配有 12 个动作标签，共 {12*len(anchors):,} 组。相同状态下只改第一次动作，之后恢复几何控制。记录未来 2 s 的贴壁时间、最小壁距与沿管腔推进，以及全程终靶、安全、触壁和粒子事件。已存在的上轮完整分支结果在相同起点直接复用，同时重算局部指标。另收集 {len(approaches):,} 个沿途决策观测作预警监督，其中 {sum(a['wall_next_2s'] for a in approaches)} 个在随后 2 s 内触壁。",
        '',f"原来的 17 个可纠正触壁回合全部纳入训练，实际跨 {routes(original)} 条路线，旧面板的测试、验证场景已明确转作训练。对这 17 个决策点，用同一组理想投影轮廓估算未来 1 s 的两视角最小净空（团中心至投影边界，未扣团半径），单凭最大化这个二维量能选出安全动作 {sum(r['clearance_only_safe']=='True' for r in original)}/17 次。训练标签始终以仿真实际三维运动判定。",
        '', '## 对照设计','','两种局部视觉表示使用相同的 12 动作与分叉阶段点。原表示使用八条投影壁距射线；新表示用相机估计位置截取 XY、XZ 两个 3.2 mm 视野（81×81 采样点），估计各候选运动沿途离投影边界的距离。两张轮廓来自仿真中已有的理想二值投影，未经真实相机分割验证。小集和扩充集使用同样的轮廓特征、网络、优化器、种子与单模型 1,200 次更新。多头网络学习各动作相对几何动作的全程结果评分、短时触壁概率及最小壁距。动作结果评分包含安全到靶、到达、局部和全程触壁、粒子事件和推进。触壁预警另使用安全通行和临近触壁样本。三套设计各训练三个权重，均为离线反事实监督，无新增在线 DQN 更新。','',
        '实际决策优先保留上轮策略的粒子等干预；若未干预、双目有效、与前次干预相隔至少 2 s，才允许新的壁面模块在预测原动作触壁概率至少 0.30、替代动作的预测风险下降且收益足够时介入。12 个动作始终参与壁面评分。用新验证场景比较收益阈值 0.25 和 0.85。按全程安全净救回数、较少损失、普通到靶数、触壁时长及时间选定各版本阈值，选出扩充集的训练候选用于主比较。','',
        f"验证场景 {len(panels['validation'])} 个，独立测试场景 {len(panels['test'])} 个，种子与训练不重合；均包含两条路线、四种流况和两种粒子布局。从投放起运行作为主要指标。另对新测试集首次触壁病例从相同事件前状态启用策略作诊断。静态解剖模型可跨分割复用，场景种子不等于独立患者。",'','## 结果','',
        f"验证选出 {names[best]}，阈值 {lock['margins'][best]}。下表均是从投放起运行。每种方法使用验证选定的阈值，验证和测试均以相同场景逐回合配对。",'',
        '| 策略 | 验证安全到靶 | 独立测试安全到靶 | 救回 / 损失，相对上轮 | 到靶 | 平均触壁（s） | 计分时间（s） | 粒子事件 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for version in names:
        v=next(r for r in val if r['version']==version and r['phase']=='release' and r['subset']=='all' and
               (version=='previous' or float(r['margin'])==lock['margins'][version]))
        r=lookup(m,version,'release','all')
        doc.append(f"| {names[version]} | {v['safe']}/{v['n']} | {r['safe']}/{r['n']} | {r['saved']} / {r['harmed']} | {r['arrived']}/{r['n']} | {float(r['wall_s']):.3f} | {float(r['time_s']):.2f} | {r['particle_events']} |")
    doc+=['',f"主比较的救回回合覆盖 {routes(gained)} 条路线，损失回合覆盖 {routes(harmed)} 条路线。按测试场景种子整体重采样 5,000 次，安全到靶率变化的探索性 95% 区间为 {lo:.1f} 至 {hi:.1f} 个百分点。失败按原截止时间计入均值。",
          '',f"单看是否到靶，配对结果中有 {len(new_arrivals)} 个此前未到靶的回合到达，另有 {len(new_misses)} 个此前到靶的回合未到，后者分布在 {routes(new_misses)} 条路线。这一变化单独计入普通到靶率。",
          '',f"在 {len(wall_options)} 个首次触壁训练回合中，原选定时刻有 {sum(v['original'] for v in wall_options.values())} 个能靠换一次动作安全到靶。计入靠前和靠后的决策点后，共有 {len(recoverable)} 个回合包含成功替代。这些标签只描述随后使用几何控制的结果。",
          '',f"独立测试每条路线对应四种流况和两种粒子布局。按解剖模型及整条中心线路径的节点序列核对，训练中未见过的完整测试路线有 {routes(novel_route_runs)} 条。只看这些路线的 {len(novel_route_runs)} 个回合，上轮策略安全到靶 {sum(old[case_key(r)]['safe'] for r in novel_route_runs)} 次，新策略安全到靶 {sum(r['safe'] for r in novel_route_runs)} 次。不同路线可以共享部分分支。",'',
          '| 主比较分组 | 回合 | 上轮安全 | 新策略安全 | 救回 / 损失 |','|---|---:|---:|---:|---:|']
    for phase,subset,name in [('release','natural','自然粒子布局'),('release','seeded_particle','人工设置近遇'),('release','weak','弱流'),('release','strong','强流'),('release','pulse','脉动流'),('release','jump','流速突变'),('release','wall','几何基线首次触壁病例，全程'),('matched','wall','触壁前同状态开始干预')]:
        r=lookup(m,best,phase,subset)
        doc.append(f"| {name} | {r['n']} | {r['previous_safe']} | {r['safe']} | {r['saved']} / {r['harmed']} |")
    doc+=['',f"独立测试的 {len(matched)} 个几何策略首次触壁病例中，从选定决策点只强制改一次动作、随后恢复几何控制，有 {len(possible)} 个病例至少有一种动作可安全到靶。该组中上轮从共同起点介入安全 {sum(r['safe'] for r in old07.values())} 次，新策略安全 {sum(r['safe'] for r in matched)} 次。这个枚举上界仅适用于此时刻的单次动作干预。",'',
          f"有单动作解的 {len(rescuable_runs)} 个独立测试回合里，新策略在该时刻选中已验证安全动作 {first_safe} 次。首个决策的记录为{reason_summary or '空'}。从投放起测试，新增壁面模型在 {sum(r['wall_changes']>0 for r in actual)}/{len(actual)} 个回合中至少改过一次动作。",'',
          '[逐流况测试表](test_metrics.csv) · [验证选型](selected.json) · [训练更新](fit.jsonl) · [逐回合数据](test_policy_runs.jsonl) · [独立逐动作重放](independent_wall_actions.jsonl)','',
          '## 复现','','验证选定的策略合并三个种子的动作评分，并沿用上一轮已冻结的控制器。对应权重为 '+ '、'.join(f'[{seed}]({best}_{seed}.pt)' for seed in (41,73,101))+'。','',
          '项目 Python 环境设置 OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、OMP_NUM_THREADS 为 1。从项目根目录顺序运行。','',
          '```bash','python scripts/v3/build_wall_cases.py','python scripts/v3/build_wall_cases.py --label','python scripts/v3/mine_wall_approaches.py','python scripts/v3/package_wall_cases.py','python scripts/v3/train_wall_policy.py','python scripts/v3/evaluate_wall_policy.py --split validation','python scripts/v3/evaluate_wall_policy.py --split test','python scripts/v3/report_wall_cases.py','```','']
    (DEST/'REPORT.md').write_text('\n'.join(doc))


if __name__=='__main__':
    main()
