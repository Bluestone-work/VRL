"""Produce the single-encounter experiment report from audited episode-level records."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.single_encounters import DEST, read
from scripts.v3.score_encounters import case_key, csvfile, summary


def interval(group):
    buckets=defaultdict(list)
    for r in group:
        buckets[r['task']].append(int(r['safe'])-int(r['baseline_safe']))
    tasks=list(buckets)
    rng=np.random.default_rng(310)
    sample=rng.integers(len(tasks),size=(5000,len(tasks)))
    num=np.array([sum(buckets[k]) for k in tasks])
    den=np.array([len(buckets[k]) for k in tasks])
    return np.percentile(100*num[sample].sum(axis=1)/den[sample].sum(axis=1),[2.5,97.5])


def main():
    anchors={case_key(a):a for a in read(DEST/'test_anchors.jsonl')}
    tests=read(DEST/'test_results.jsonl')
    oracle=defaultdict(list)
    for r in read(DEST/'test_forced_actions.jsonl'):
        oracle[case_key(r)].append(r)
    cfg=json.loads((DEST/'locked.json').read_text())
    assert all(len(rows)==12 for rows in oracle.values())
    assert set(oracle)=={k for k,a in anchors.items() if not a['safe']}
    learned=[r for r in tests if r['mode']==cfg['mode']]
    release=[r for r in learned if r['phase']=='release']
    paired=[r for r in learned if r['phase']=='encounter']
    prior=[r for r in tests if r['mode']=='prior']
    previous=read(DEST/'previous_dqn_test.jsonl')
    seeds=sorted({r['seed'] for r in previous})
    to_prev=[]
    for s in seeds:
        old={case_key(r):r for r in previous if r['seed']==s}
        for variant in ('all','natural','seeded_particle'):
            sub=[r for r in release if variant in ('all',r['variant'])]
            to_prev.append(dict(previous_seed=s,variant=variant,n=len(sub),
                        previous_safe=sum(old[case_key(r)]['safe'] for r in sub),learned_safe=sum(r['safe'] for r in sub),
                        gained=sum(r['safe'] and not old[case_key(r)]['safe'] for r in sub),
                        lost=sum(not r['safe'] and old[case_key(r)]['safe'] for r in sub)))
    csvfile('paired_to_previous.csv',to_prev)
    win={case_key(r) for r in paired if not r['baseline_safe'] and r['safe']}
    possible={k for k,g in oracle.items() if any(r['safe'] for r in g)}
    base={case_key(r):r for r in prior}
    local=[]
    for name in ['all','wall','particle_contact','particle_near','backslip','other_failure','clean']:
        g=[r for r in paired if name in ('all',r['kind'])]
        if not g:
            continue
        b=[base[case_key(r)] for r in g]
        local.append(dict(kind=name,n=len(g),prior_contacts=sum(r['window_contact'] for r in b),
            learned_contacts=sum(r['window_contact'] for r in g),
            contacts_prevented=sum(old['window_contact'] and not new['window_contact'] for old,new in zip(b,g)),
            contacts_introduced=sum(not old['window_contact'] and new['window_contact'] for old,new in zip(b,g)),
            prior_mean_progress_mm=np.mean([r['window_progress'] for r in b]),
            learned_mean_progress_mm=np.mean([r['window_progress'] for r in g])))
    csvfile('window_metrics.csv',local)
    forced=[]
    for kind in sorted({a['kind'] for a in anchors.values()}):
        ks={k for k,a in anchors.items() if a['kind']==kind and k in oracle}
        forced.append(dict(kind=kind,baseline_unsafe=len(ks),single_action_rescuable=len(ks&possible),
                           learned_rescued=len(ks&win),overlap=len(ks&win&possible)))
    csvfile('forced_action_summary.csv',forced)
    doc=['# 单团危险片段的配对训练与测试','','## 冻结测试','','每个回合都在正确分支到达靶点且全程无壁面或粒子接触才计为安全到靶。每种布局有 96 个路线与流况组合，来自 12 个全新场景种子、六种解剖模型。两种布局共享路线，回合并非相互独立。','','| 使用 RL 的时刻 | 粒子布局 | 回合 | 几何策略安全 | 学习策略安全 | 救回 | 损失 | 到靶（几何→学习） | 粒子碰撞事件（几何→学习） |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,group in [('投放起全程',release),('事件前同状态',paired)]:
        for variant,desc in [('natural','自然'),('seeded_particle','设置近遇'),('all','合计')]:
            g=[r for r in group if variant in ('all',r['variant'])]
            m=summary(g)
            old_events=sum(base[case_key(r)]['particle_events'] for r in g)
            doc.append(f"| {label} | {desc} | {m['n']} | {m['baseline_safe']} | {m['safe']} | {m['rescued']} | {m['harmed']} | {m['baseline_arrived']} → {m['arrived']} | {old_events} → {m['particle_events']} |")
    lo,hi=interval(release)
    doc+=['',f'从投放起运行，安全到靶率差的场景聚类自助法 95% 区间为 {lo:.1f} 至 {hi:.1f} 个百分点（按 12 个场景种子重采样 5,000 次）。自然布局与人工设置近遇应分别解读。','',
          f'在几何策略未安全到靶的 {len(oracle)} 个回合，每个选定时刻分别强制 12 个动作，随后恢复几何控制直至原靶点和原截止时间。至少一种动作能救回 {len(possible)} 个回合；从相同状态启用学习策略救回 {len(win)} 个，两组重合 {len(possible&win)} 个。该对照只检验一次动作干预，无法排除连续改变动作的作用。','',
          '## 数据与训练','','每个场景先让未训练的几何评分控制单团跑一遍。训练、验证、测试分别使用 16、15、12 个场景，按场景种子隔离。每个场景有两条单团路线，测试四种流况。自然布局沿用仿真初始化的动态粒子，设置近遇时将一个既有的被动粒子在投放前移至指定路线前方约 2.2–2.95 mm（短路线取路线长的 55%），其后仍按相同动力学运动。突变流也参与本轮训练。','',
          '每个回合取一个主要事件。若有接触，选首次物理接触，并列时粒子接触优先；其次为逆流下沿管腔累计倒退至少 0.15 mm、最近粒子表面间隙低于 0.20 mm、其余失败。安全无事件回合取中段对照。从事件前约 1 s 向前对齐最近的策略决策。使用原相机、模拟器和策略从投放重放共同前缀，逐次核对前缀位置、活动粒子、控制历史及四帧策略观测形成的摘要。所有主要锚点此前均无接触。事件真值只用于选片、标注和诊断。','',
          '训练使用 227 个决策窗口，其中含 60 个安全无事件对照，并对少见的接触与倒退加入更靠近事件的同回合决策。每个窗口从相同状态各试 12 个动作，共 2,724 次分支仿真。首次动作之后由几何控制接续，标注未来 2 s 或提前终止时的回报。回报包括沿管腔推进、首次接触指示、触壁时长、粒子事件和近距离暴露、逆流倒退、到达和失团。每个动作标签减去该窗口几何策略动作的实测回报。','',
          '用三个按训练场景自助抽样的网络拟合动作回报差，每个网络更新 900 次。这是基于仿真回报的离线策略改进。本轮没有执行新的在线 DQN 更新。部署仅使用局部双视角衍生的观测、候选位移和既有几何评分。均值减一个网络间标准差用于筛选干预。验证比较直接按回报差干预、可见风险加干预间隔及额外接触概率约束三种方式。后两种用估计推进偏慢、预计管壁余量低或有可见近粒子触发，学习改动之间至少间隔 2 s。额外的接触概率模型只使用训练分支标签。','',
          f"以验证集从投放起的净救回数、较少损失、到靶数和时间依次选定学习配置。共比较 8 个配置，选出 {cfg['mode']}、阈值 {cfg['margin']}，验证净救回 {cfg['validation_net']} 个、损失 {cfg['validation_harmed']} 个。权重与阈值在测试前冻结。事件前同状态模式使用事后确定的启用时刻，属于诊断；从投放运行的组没有这个信号。",'',
          '## 明细与复现','',
          '[配对测试明细](test_summary.csv) · [前两秒接触与进展](window_metrics.csv) · [与上一轮 DQN 的配对](paired_to_previous.csv) · [逐动作可救回病例](forced_action_summary.csv) · [验证比较](validation_summary.csv) · [训练更新记录](fit.jsonl) · [模型选择](locked.json)','',
          '项目 Python 环境使用单线程 BLAS。从项目根目录按顺序执行下列入口。','',
          '```bash','python scripts/v3/single_encounters.py','python scripts/v3/encounter_returns.py','python scripts/v3/learn_encounter_policy.py','python scripts/v3/learn_encounter_policy.py --guarded-validation','python scripts/v3/learn_encounter_policy.py --contact-validation','python scripts/v3/score_encounters.py','python scripts/v3/score_encounters.py --test','python scripts/v3/plot_single_encounters.py','python scripts/v3/report_single_encounters.py','```','']
    event_rows=[r for r in prior if r['kind']=='particle_contact']
    see=sum(r['particle_seen_now'] for r in event_rows)
    hist=sum(r['particle_seen_history'] for r in event_rows)
    all_local=local[0]
    pre_compare=[r for r in to_prev if r['variant']=='all']
    comparison='，'.join(f"种子 {r['previous_seed']} 的原 DQN 为 {r['previous_safe']}/{r['n']}；新策略相对它新增 {r['gained']}、损失 {r['lost']} 次" for r in pre_compare)
    rescued=[r for r in release if r['safe'] and not r['baseline_safe']]
    affected_routes={(r['task'],r['team']) for r in rescued}
    details=[
        '## 局部事件和原有 DQN','',
        f'从投放起救回的 {len(rescued)} 个回合分布在 {len(affected_routes)} 条不同的单团路线。相同路线在四种流况下重复，不能把这些回合都算作不同解剖证据。','',
        f"同一起点后的前 2 秒，学习干预避免 {all_local['contacts_prevented']} 次原有接触，同时新增 {all_local['contacts_introduced']} 次接触。完整到靶统计也覆盖这两秒之后的风险。",
        '',f"以粒子碰撞为主要事件的 {len(event_rows)} 个测试片段中，启用时相机当前检测帧有 {see} 个片段检测到任一粒子，四帧历史有 {hist} 个片段曾检测到粒子。检测到任一粒子并不能确认就是随后发生接触的那颗。",'',comparison+'。','']
    pos=doc.index('## 数据与训练')
    doc[pos:pos]=details
    if (DEST/'example_cases.json').exists():
        examples=json.loads((DEST/'example_cases.json').read_text())
        names={'rescued_case':'救回病例','harmed_case':'新增损失病例','missed_rescue':'单次改动作可救回但策略错过的病例'}
        doc+=['## 同一起点的实际轨迹指标','',' · '.join(f'[{names[n]}]({n}.pdf)' for n in examples),'']
    (DEST/'REPORT.md').write_text('\n'.join(doc))


if __name__=='__main__':
    main()
