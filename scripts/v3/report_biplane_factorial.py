"""Summarize paired test routes for the two visual navigation ablations."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.audit_biplane_factorial import ARMS, OUT, ROOT, exp

LABELS = ('原始直接 DQN', '仅下一阶段点', '仅图像候选', '两项同时启用')


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def percent(a, b):
    return f'{a}/{b}（{100*a/b:.2f}%）' if b else '0/0'


def report():
    panels = json.loads((exp.OUT/'panels.json').read_text())
    test = panels['confirm']
    train_keys = None
    route_fields = ('index','scene_seed','anatomy','start','target','flow')
    held = {(r['anatomy'],r['start'],r['target']) for group in panels.values() for r in group}
    held_seeds = {r['scene_seed'] for group in panels.values() for r in group}
    assert len(test)==768 and len(held)==len(held_seeds)==960
    metrics, outcomes, forks = [], [], []
    validation = {}
    checkpoints = []
    for arm, label in zip(ARMS, LABELS):
        folder = ROOT / ('forks_dqn_'+arm)
        rows = json.loads((folder/'confirm.json').read_text())
        audit = read_csv(OUT/(arm+'_forks.csv'))
        assert len(rows)==len(audit)==len(test)
        assert all(all(r[k]==v for k,v in c.items()) and int(a['index'])==c['index']
                   for r,a,c in zip(rows,audit,test))
        batches = [r for f in sorted((folder/'batches').glob('*.json')) for r in json.loads(f.read_text())]
        keys = [tuple(r[k] for k in route_fields) for r in batches]
        assert len(keys)==10000 and len({k[0] for k in keys})==10000
        assert all(k[1] not in held_seeds and k[2:5] not in held for k in keys)
        assert all(sum(r['action_counts'])==r['decisions'] for r in batches+rows)
        if train_keys is None:
            train_keys=keys
        else:
            assert keys==train_keys
        valid = read_csv(folder/'validation.csv')
        assert [int(r['episodes']) for r in valid]==list(range(0,10001,1000))
        best = max(valid[1:],key=lambda r:(int(r['safe']),-int(r['collision']),-float(r['mean_scored_s']),-int(r['episodes'])))
        selection=json.loads((folder/'selection.json').read_text())
        assert int(best['episodes'])==selection['episodes']
        model=folder/f"{arm}_forks_{selection['episodes']}.pt"
        assert model.is_file()
        checkpoints.append(f'[{label}](../{folder.name}/{model.name})')
        validation[label] = [int(r['safe']) for r in valid]
        counts=Counter(r['ending'] for r in rows)
        success=np.array([r['ending']=='success' for r in rows])
        fork_num=np.array([int(r['forks']) for r in audit])
        if forks:
            assert np.array_equal(fork_num,forks[0])
        forks.append(fork_num)
        outcomes.append(success)
        a={key:sum(int(r[key]) for r in audit) for key in
           ('forks','entered','correct','wrong','unresolved','repeat_hold_near','repeat_hold_aligned')}
        assert a['entered']==a['correct']+a['wrong']+a['unresolved']
        wall=Counter(r['wall_phase'] for r in audit if r['wall_phase'])
        assert sum(wall.values())==sum(r['wall'] for r in rows)
        timeout_actions=[r['action_counts'] for r in rows if r['ending']=='timeout']
        metrics.append(dict(arm=arm, method=label, checkpoint=selection['episodes'], validation_safe=selection['safe'],
                            safe=counts['success'],collision=counts['collision'],timeout=counts['timeout'],lost=counts['lost'],
                            wall=sum(r['wall'] for r in rows),particle=sum(r['particle'] for r in rows),
                            timeout_hold=sum(r[-1] for r in timeout_actions),timeout_decisions=sum(map(sum,timeout_actions)),
                            **a,**{'wall_'+k:wall[k] for k in ('unseen','entered','correct','wrong','no_fork')}))
    exp.table(OUT/'summary.csv',metrics)
    pairs=[]
    for i,j in ((0,1),(0,2),(0,3),(1,3),(2,3)):
        a,b=outcomes[i],outcomes[j]
        wins=int(np.sum(b & ~a)); losses=int(np.sum(a & ~b))
        pairs.append(dict(reference=LABELS[i],method=LABELS[j],additional=wins,lost=losses,
                          difference_pp=100*(wins-losses)/len(test),
                          paired_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.))
    exp.table(OUT/'paired.csv',pairs)

    lines=['# 双目观测与局部路径点的四组消融','',
           '三组新实验并行训练，原始直接 DQN 复用已完成的基线。每组训练 10,000 回合，24,000 次更新，训练种子 11301。已核对四组逐回合训练路线与血流条件。速度上限 1.50 mm/s，奖励、探索率、优先回放及跟踪器一致。所有组从随机权重开始，同形状的初始参数相同，新增的五个输入通道初始权重为零。每 1,000 回合在固定 192 条路线上验证，按安全到达数、碰撞数、计分时间和轮次选型。768 条测试路线与训练、验证按路线和场景种子隔离，沿用此前的评估面板。','',
           '下一阶段观测使用预先标定的下一个分叉中心或终点，提供相对方向、对数距离和有效位。在最后一个阶段五个新增通道为零。图像候选从双目局部分割图的 166 条对齐三维射线搜索开放方向，每个方向需在两个投影中都有连续支持，角度去重后产生最多八个短步候选（最长 0.45 mm），缺位沿用原候选。各组均有 12 个动作，保留直进、短进、后退、保持，最后的动作由 DQN 选取。','',
           '|方法|选型回合|验证安全到达 /192|测试安全到达 /768|碰撞|超时|失团|','|---|---:|---:|---:|---:|---:|---:|']
    for m in metrics:
        lines.append(f"|{m['method']}|{m['checkpoint']}|{m['validation_safe']}|{percent(m['safe'],768)}|{m['collision']}|{m['timeout']}|{m['lost']}|")
    lines+=['','|配对参照|比较方法|新增成功|原成功转失败|净变化（百分点）|双侧配对检验 p|','|---|---|---:|---:|---:|---:|']
    for p in pairs:
        lines.append(f"|{p['reference']}|{p['method']}|{p['additional']}|{p['lost']}|{p['difference_pp']:+.2f}|{p['paired_p']:.4g}|")
    rates=100*np.mean(np.stack(outcomes),axis=1)
    look_effect=((rates[1]-rates[0])+(rates[3]-rates[2]))/2
    candidate_effect=((rates[2]-rates[0])+(rates[3]-rates[1]))/2
    interaction=rates[3]-rates[2]-rates[1]+rates[0]
    lines+=['',f'以安全到达率为指标，对另一个模块的开关取等权平均，下一阶段观测主效应为 {look_effect:+.2f} 个百分点，图像候选主效应为 {candidate_effect:+.2f} 个百分点。交互作用（两项同时开启相对各自增益相加的差）为 {interaction:+.2f} 个百分点。',
            '', '同一面板的既有参照为几何规则 319/768（41.54%）和分叉专项残差 DQN 275/768（35.81%）。']
    lines+=['','配对检验按不一致路线使用精确二项检验，列出未经多重比较校正的 p 值。所有训练对比均为单一训练种子。','',
            '|途经分叉数|路线数|'+'|'.join(LABELS)+'|','|---:|---:|---:|---:|---:|---:|']
    for n in np.unique(forks[0]):
        subset=forks[0]==n
        lines.append('|'+ '|'.join([str(n),str(subset.sum())]+[percent(int(r[subset].sum()),int(subset.sum())) for r in outcomes])+'|')
    lines+=['','|方法|到达计划分叉|进入后首次正确出叉|首次错误出叉|已接近但未出叉|连续保持时有可见对准候选|超时决策中保持|','|---|---:|---:|---:|---:|---:|---:|']
    for m in metrics:
        lines.append('|'+ '|'.join([m['method'],percent(m['entered'],m['forks']),percent(m['correct'],m['entered']),str(m['wrong']),str(m['unresolved']),percent(m['repeat_hold_aligned'],m['repeat_hold_near']),percent(m['timeout_hold'],m['timeout_decisions'])])+'|')
    lines+=['','每个计划分叉每条路线至多计一次，沿血管距中心 0.75 mm 内记为进入；首次沿正确或错误出口达到距中心 0.30 mm 记为已出叉，其余记为未出叉。分母随策略实际抵达的路口变化。连续保持从第二个连续保持动作起逐次计数，仅在分叉 0.75 mm 内统计。候选步长超过 0.05 mm、指向正确出口内 0.45 mm 处的夹角小于 35°，且八个沿途采样点均在两个可见管腔投影内，记为可见对准候选。这是几何代理指标，未对替代动作进行流体动力学反事实仿真。核对重放的 768 条逐路线终止原因和 12 项动作计数与原评测一致。','',
           '|首次触壁时最近的计划分叉|'+ '|'.join(LABELS)+'|','|---|---:|---:|---:|---:|']
    for k,label in [('unseen','尚未进入'),('entered','已进入，尚未出叉'),('correct','已首次正确出叉'),('wrong','已首次错误出叉'),('no_fork','路线无内部分叉')]:
        lines.append('|'+ '|'.join([label]+[str(m['wall_'+k]) for m in metrics])+'|')
    lines+=['','触壁阶段按当时最近的计划分叉归类，因此已正确出叉还包括沿后续管段航行后发生的触壁。','',
            '[验证曲线](validation.png) · [汇总数据](summary.csv) · [逐路线配对统计](paired.csv)','',
            '选中模型　'+' · '.join(checkpoints)]
    exp.save_text(OUT/'REPORT.md','\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
    for y,label in zip(validation.values(),('Baseline','Next landmark','Image candidates','Both')):
        ax.plot(range(0,10001,1000),y,'o-',label=label)
    ax.set(xlabel='Training episodes',ylabel='Safe validation arrivals / 192')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'validation.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    report()
