"""Audit the centreline IPPO runs and tabulate their paired comparison to earlier controllers."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import ACTION_NAMES
from scripts.v3.train_waypoint_ippo import OUT, LONG, SHORT, IDS, SEEDS, CHECKPOINTS, score, WaypointActorCritic


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def matching(rows, **keys):
    return [r for r in rows if all(r[k] == v for k,v in keys.items())]


def selected_rows(folder, split):
    selected = json.loads((folder/'selected.json').read_text())
    return [r for r in read(folder/f'{split}.jsonl') if selected[str(r['seed'])] == r['epoch']]


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    out = parser.parse_args().out
    scenarios = json.loads((SHORT/'scenarios.json').read_text())
    protocol = json.loads((out/'protocol.json').read_text())
    selected = json.loads((out/'selected.json').read_text())
    train = read(out/'training.jsonl')
    updates = read(out/'updates.jsonl')
    val = read(out/'validation.jsonl')
    test = read(out/'test.jsonl')
    assert len(train) == 320 and len(updates) == 40 and len(val) == len(test) == 120
    assert all(r['action_ids']==list(IDS) for r in train+val+test)
    assert all(r['transitions']==sum(r['candidate_counts']) for r in train)
    for s in SEEDS:
        assert [r['task'] for r in matching(train,seed=s)] == protocol['training_order']
        for i in range(1,21):
            label = matching(updates,seed=s,epoch=i)
            assert len(label) == 1
            n = sum(r['transitions'] for r in matching(train,seed=s,epoch=i))
            assert n == label[0]['samples'] and label[0]['updates'] == 4*((n+127)//128)
        assert selected[str(s)] == max(CHECKPOINTS,key=lambda e:score(matching(val,seed=s,epoch=e)))
        for e in CHECKPOINTS:
            ck=torch.load(out/f'ippo12_{s}_r{e}.pt',weights_only=True,map_location='cpu')
            assert ck['seed']==s and ck['epoch']==e and tuple(ck['action_ids'])==IDS
            WaypointActorCritic().load_state_dict(ck['state_dict'])
            for split,rows in [('validation',val),('test',test)]:
                expected={(r['base_task_hash'],r['configuration_hash']) for r in scenarios[split]}
                assert {(r['task'],r['configuration_hash']) for r in matching(rows,seed=s,epoch=e)} == expected

    baselines=read(LONG/'baselines.jsonl')
    models={'ippo12':selected_rows(out,'test'),'ippo12_final':matching(test,epoch=20),
            'dqn12':selected_rows(LONG,'test'),'ippo13':matching(baselines,method='ippo'),
            'rule12':matching(read(SHORT/'test.jsonl'),design='rule'),'pursuit':matching(baselines,method='pursuit')}
    names=dict(ippo12='IPPO，12 动作，验证选轮',ippo12_final='IPPO，12 动作，第 20 轮',
               dqn12='DQN，12 动作，验证选轮',ippo13='原版 IPPO，13 条命令',rule12='中心线 12 动作规则',pursuit='Pursuit')
    expected={(r['base_task_hash'],r['configuration_hash'],r['suite']) for r in scenarios['test']}
    for rows in models.values():
        for s in {r['seed'] for r in rows}:
            rr=matching(rows,seed=s)
            assert len(rr)==30 and {(r['task'],r['configuration_hash'],r['suite']) for r in rr}==expected
    metrics=['safe_success','success','T_last_deadline_scored_s','conflict','wall_contact_robot_s',
             'lost_any','obstacle_collision_events','obstacle_contact_robot_s','spacing_violation_pair_s','target_coverage']
    summary=[]
    for model,rows in models.items():
        for suite in ['all','ordinary','crossing']:
            part=rows if suite=='all' else matching(rows,suite=suite)
            for s in ['pooled',*sorted({r['seed'] for r in rows})]:
                rr=part if s=='pooled' else matching(part,seed=s)
                summary.append(dict(model=model,suite=suite,seed=s,n=len(rr),**{k:np.mean([r[k] for r in rr]) for k in metrics}))
    write_csv(out/'metrics.csv',summary)
    def table(rows):
        num=lambda k:sum(r[k] for r in rows)
        return (f"{num('safe_success')}/{len(rows)} | {num('success')}/{len(rows)} | "
                f"{num('T_last_deadline_scored_s')/len(rows):.1f} | {num('conflict')}/{len(rows)} | "
                f"{num('wall_contact_robot_s')/len(rows):.2f} | {num('lost_any')}/{len(rows)} | {num('obstacle_collision_events')}")
    header='| 模型 | 安全成功 | 全靶成功 | 平均末靶时间 s | 间距冲突 | 平均触壁 团·s | 丢团 | 粒子碰撞事件 |'
    bar='|---|---:|---:|---:|---:|---:|---:|---:|'
    lines=['# IPPO 使用 DQN 的 12 个中心线动作','',
           'IPPO 从头学习局部分类策略和每团自己的价值估计，所有团共享参数。取消原版 IPPO 中整条 Pursuit 命令，直接复用 DQN 的 12 个局部参考点、几何和团距掩码、连续跟踪器、通常 0.5 s 的决策周期及 0.1 s 的控制周期。保留高层路线和协调器。训练奖励采用相同的接触惩罚和 0.20 mm 壁面/粒子净空预警。','',
           '输入为 4 次决策 × 26 维局部观测及 12 维掩码。共享编码层采用与 DQN 相同规格的 32 单元 LSTM 和 64 单元全连接层，输出分类策略与局部价值。训练使用掩码分类采样和按团分别计算的 GAE。目标到达、丢失或协调器接管时截断该团转移。测试始终选可行动作中概率最高的一项。原版 IPPO 的图像、额外流速特征、原训练数据及旧权重未带入此次训练。','',
           '沿用 DQN 的种子 41、73 和同一训练顺序，训练集 32 个任务，普通和三团交叉各半，每个任务共执行五遍。每个种子 20 轮 × 8 回合。PPO 每轮只使用本轮数据，4 遍小批量更新，批量大小 128，学习率 0.0003，裁剪 0.2，熵权重 0.01，GAE λ 为 0.95/决策，γ 为 0.995/控制步。相同的是任务和回合预算，DQN 每个种子原有 4,800 次离策略更新。','',
           '| 训练种子 | 回合 | 团级决策转移 | PPO 更新 | 验证选中轮次 |','|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        lines.append(f"| {s} | 160 | {sum(r['transitions'] for r in matching(train,seed=s)):,} | {sum(r['updates'] for r in matching(updates,seed=s)):,} | {selected[str(s)]} |")
    lines+=['','## 验证集选轮','',
            '验证和测试各 30 个独立基础任务，覆盖相同 15 种解剖，每种各一普通任务和另一三团交叉任务。按种子在第 10 和第 20 轮间选择，依次优先考虑安全成功、全靶成功、较少冲突、较短末靶时间和较少接触。所有任务复用 DQN 的配置，旧方法的数值读取逐回合存档并核对配置哈希。','',header,bar]
    for s in SEEDS:
        for e in CHECKPOINTS:
            lines.append(f'| {s}，第 {e} 轮 | '+table(matching(val,seed=s,epoch=e))+' |')
    lines+=['','## 测试','',header,bar]
    for m,rows in models.items():
        lines.append('| '+names[m]+' | '+table(rows)+' |')
    lines+=['','分母为任务与训练种子的组合。失败末靶时间记 300 s。安全成功要求全部到靶且无触壁、粒子接触、碰撞或丢团。中心距低于 2 mm 的间距冲突单独评估。','',
            '### 按任务和种子拆分','',header,bar]
    for suite,cn in [('ordinary','普通'),('crossing','三团交叉')]:
        for m in ('ippo12','dqn12','ippo13','rule12'):
            lines.append(f'| {cn} · {names[m]} | '+table(matching(models[m],suite=suite))+' |')
    for s in SEEDS:
        lines.append(f'| IPPO12 · 种子 {s} | '+table(matching(models['ippo12'],seed=s))+' |')
    lines+=['','### 配对差异','',
            '先按任务对训练种子取均值，再按 15 个解剖分组，将每个解剖的两种任务一起重采样 10,000 次。括号为 95% 百分位区间，仅反映本面板的任务抽样波动。正号表示新 IPPO 更高或更慢。','',
            '| 对照 | 安全成功率差 pp | 全靶成功率差 pp | 末靶时间差 s | 间距冲突率差 pp |','|---|---:|---:|---:|---:|']
    boot=np.random.default_rng(20261201).integers(0,15,(10000,15))
    for m in ('dqn12','ippo13','rule12','pursuit'):
        cols=[]
        for k in metrics[:4]:
            delta=np.array([np.mean([r[k] for r in matching(models['ippo12'],anatomy=a)])-
                            np.mean([r[k] for r in matching(models[m],anatomy=a)])
                            for a in sorted({r['anatomy'] for r in models['ippo12']})]) * (1 if k.startswith('T_') else 100)
            lo,hi=np.percentile(delta[boot].mean(1),[2.5,97.5])
            cols.append(f'{delta.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]')
        lines.append('| '+names[m]+' | '+' | '.join(cols)+' |')
    lines+=['','## 选了什么动作','',
            '下表统计测试时实际选择的参考点次数。协调等待排除，选择参考点后发生的血流漂移与执行保护仍计入任务结果。八个偏移动作的目标都在前方截面。','',
            '| 动作 | IPPO12 次数（%） | DQN12 次数（%） | 12 动作规则次数（%） |','|---|---:|---:|---:|']
    freqs={}
    for m in ('ippo12','dqn12','rule12'):
        freqs[m]=np.sum([r['candidate_counts'] for r in models[m]],axis=0)
    for i,uid in enumerate(IDS):
        cells=[f'{v[i]:,}（{v[i]/v.sum()*100:.2f}%）' for v in freqs.values()]
        lines.append(f'| {ACTION_NAMES[uid]} | '+' | '.join(cells)+' |')
    lines+=['','### 新 IPPO 的两个训练种子','','按最终验证选中的策略统计。各团的截面坐标系随路线转动，同一符号表示局部截面方向。','',
            '| 种子 | 局部决策次数 | 最常选择的动作 | 选择次数（占比） | 八种前方截面偏移合计 |','|---:|---:|---|---:|---:|']
    for s in SEEDS:
        v=np.sum([r['candidate_counts'] for r in matching(models['ippo12'],seed=s)],axis=0)
        idx=int(v.argmax())
        lines.append(f'| {s} | {v.sum():,} | {ACTION_NAMES[IDS[idx]]} | {v[idx]:,}（{100*v[idx]/v.sum():.2f}%） | {100*v[3:11].sum()/v.sum():.2f}% |')
    probe=read(out/'probe.jsonl')
    sample=read(LONG/'probe.jsonl')
    ps={'ippo12':probe,'dqn12':matching(sample,design='dqn'),'ippo13':matching(sample,design='ippo'),
        'rule12':matching(read(SHORT/'particle_probe.jsonl'),design='rule')}
    expected_probe={(r['base'],r['layout'],r['scenario_id']) for r in ps['rule12']}
    assert len(expected_probe)==30
    lines+=['','## 近距离粒子压力测试','',
            '另取测试集 15 个普通任务，对首团从释放起最多观察 5 s。对比原布置及前方粒子初始表面净空 0.07 mm 的布置。短程诊断不参与训练和选轮。','',
            '| 方法 | 原布置发生碰撞 | 近距发生碰撞 | 近距平均粒子接触 s | 近距平均位移 mm |','|---|---:|---:|---:|---:|']
    for m,rs in ps.items():
        seeds={r['seed'] for r in models[m]}
        assert len(rs)==len(seeds)*30
        for s in seeds:
            assert {(r['base'],r['layout'],r['scenario_id']) for r in matching(rs,seed=s)}==expected_probe
        a,b=matching(rs,layout='original'),matching(rs,layout='near')
        lines.append(f"| {names[m]} | {sum(r['events']>0 for r in a)}/{len(a)} | {sum(r['events']>0 for r in b)}/{len(b)} | {np.mean([r['particle_contact_s'] for r in b]):.3f} | {np.mean([r['displacement_mm'] for r in b]):.2f} |")
    lines+=['','复现训练、验证、测试及压力诊断可运行 `python scripts/v3/train_waypoint_ippo.py --out <新目录>`，统计入口为 `python scripts/v3/summarize_waypoint_ippo.py --out <该目录>`。','']
    new, dqn, old = (models[k] for k in ('ippo12','dqn12','ippo13'))
    verdict = (f"统一采用中心线 12 个参考点后，IPPO 与 DQN 的全靶成功分别为 "
               f"{sum(r['success'] for r in new)}/{len(new)} 和 {sum(r['success'] for r in dqn)}/{len(dqn)}，"
               f"原版 IPPO 为 {sum(r['success'] for r in old)}/{len(old)}。"
               "新旧 IPPO 同时改变了动作、输入、决策周期、奖励和训练分布，当前设计无法单独归因于其中任何一项。")
    lines[2:2] = [verdict, '']
    (out/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
