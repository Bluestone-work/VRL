"""Summarise frozen, paired outcomes and show where the success difference comes from."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.long_single_navigation import OUT as BASE

OUT=BASE/'visual_navigation_results'


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def paired(a,b):
    assert len(a)==len(b) and len(a)>0
    assert all(all(x[k]==y[k] for k in ('index','anatomy','start','target','scene_seed','flow')) for x,y in zip(a,b))
    s=np.array([int(r['safe']) for r in a])
    t=np.array([int(r['safe']) for r in b])
    diff=t-s
    win,loss=int(sum(diff==1)),int(sum(diff==-1))
    groups=np.array([r['anatomy'] for r in a])
    rng=np.random.default_rng(562)
    samples=np.zeros(10000)
    for group in sorted(set(groups)):
        v=diff[groups==group]
        samples+=rng.choice(v,size=(len(samples),len(v))).sum(1)
    lo,hi=np.percentile(samples/len(diff)*100,[2.5,97.5])
    return dict(n=len(a),baseline_safe=int(s.sum()),safe=int(t.sum()),gain=win,loss=loss,pp=100*diff.mean(),
                ci_low=lo,ci_high=hi,p=binomtest(win,win+loss).pvalue if win+loss else 1.)


def metrics(rows):
    c=Counter(r['ending'] for r in rows)
    assert c['success']==sum(r['safe'] for r in rows)
    return dict(n=len(rows),safe=c['success'],collision=c['collision'],timeout=c['timeout'],lost=c['lost'],
                scored_s=np.mean([r['time_s'] for r in rows]),
                arrived_s=np.mean([r['arrival_s'] for r in rows if r['safe']]))


def csvout(name,records):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)


def main():
    OUT.mkdir(exist_ok=True)
    groups={};src={}
    for tag in ['escape','corridor','servo','lumen','flow_recovery']:
        root=BASE/f'visual_{tag}'
        if tag in ('escape','corridor'):
            sel=json.loads((root/'selection.json').read_text()); n,k=sel['name'],Path(sel['trained']).stem
            paths=dict(rule=root/'confirm_rule_.jsonl',dqn=root/f'confirm_{n}_{k}.jsonl',
                       prior=root/f'confirm_{n}_.jsonl')
        elif tag in ('servo','lumen'):
            s=BASE/'visual_servo'
            paths=dict(rule=s/'confirm_stock_rule.jsonl')
            if tag=='servo':
                n=json.loads((s/'tracker.json').read_text())['selected']
                paths.update(dqn=s/f'confirm_{n}_dqn.jsonl',prior=s/f'confirm_{n}_prior.jsonl',
                             same_tracker_rule=s/f'confirm_{n}_rule.jsonl',stock_dqn=s/'confirm_stock_dqn.jsonl')
            else:
                k=json.loads((root/'dev_selection.json').read_text())['strength']
                paths.update(dqn=root/f'confirm_{k}_dqn.jsonl',prior=root/f'confirm_{k}_prior.jsonl',
                             same_tracker_rule=root/f'confirm_{k}_rule.jsonl')
        else:
            sel=json.loads((root/'selection.json').read_text());ratio=sel['ratio']
            paths={a:root/f'confirm_{ratio}_{a}_{Path(sel["trained"]).stem if a=="dqn" else ""}.jsonl'
                   for a in ['stock_rule','dqn','prior','lumen_rule','matched_rule']}
            paths['rule']=paths.pop('stock_rule')
        groups[tag]={arm:read(path) for arm,path in paths.items()}
        src[tag]={arm:str(path.relative_to(BASE)) for arm,path in paths.items()}
    direct=BASE/'direct_optical_dqn'
    checkpoint=Path(json.loads((direct/'selection.json').read_text())['trained']).stem
    paths=dict(rule=direct/'confirm_rule_.jsonl',dqn=direct/f'confirm_dqn_{checkpoint}.jsonl',
               prior=direct/'confirm_dqn_at_0.jsonl',teacher=direct/'confirm_teacher_.jsonl')
    groups['direct']={arm:read(path) for arm,path in paths.items()}
    src['direct']={arm:str(path.relative_to(BASE)) for arm,path in paths.items()}
    gate_root=BASE/'visual_recovery_gate'
    for label, suffix in [('gate','fit'),('disabled','off')]:
        path=gate_root/f'confirm_{suffix}.jsonl'
        groups['flow_recovery'][label]=read(path)
        src['flow_recovery'][label]=str(path.relative_to(BASE))
    audit={}
    unique=set()
    seed_ids=set()
    for label in ['escape','corridor','servo','flow_recovery','direct']:
        root=direct if label=='direct' else BASE/f'visual_{label}'
        panels=json.loads((root/'panels.json').read_text())
        case=lambda r:(r['anatomy'],r['start'],r['target'])
        current={case(r) for r in panels['confirm']}
        seeds={r['scene_seed'] for r in panels['confirm']}
        assert len(seeds)==len(current)==len(panels['confirm'])
        assert not current & unique and not seeds & seed_ids
        assert not current & {case(r) for r in panels['dev']}
        unique.update(current);seed_ids.update(seeds)
        audit[label]=dict(confirmation_routes=len(current),unique_scene_seeds=len(seeds),anatomies=len({r['anatomy'] for r in panels['confirm']}))
    for tag,log,budget in [('escape','centre_training.jsonl',512),('corridor','track_escape_training.jsonl',1024),
                           ('flow_recovery','training.jsonl',1536),('direct','training.jsonl',512)]:
        rows=read((direct if tag=='direct' else BASE/f'visual_{tag}')/log)
        assert len(rows)==len({r['index'] for r in rows})==budget
        assert not {case(r) for r in rows} & unique
        assert all(r['ending'] in ('success','timeout','collision','lost') for r in rows)
        audit[tag]['training_episodes']=budget
    demos=read(direct/'distillation.jsonl')
    assert len(demos)==128 and not {case(r) for r in demos} & unique
    audit['direct']['distillation_episodes']=len(demos)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=1))
    primary=[];comparisons=[];summary=[];byflow=[];transitions=[];actions=[]
    for tag,arms in groups.items():
        for name,v in arms.items():
            counts=np.asarray([r['actions'] for r in v]).sum(axis=0)
            actions.extend(dict(study=tag,arm=name,action=i,decisions=int(n),fraction=float(n/counts.sum()))
                           for i,n in enumerate(counts))
            if name!='rule':
                changes=Counter((a['ending'],b['ending']) for a,b in zip(arms['rule'],v))
                transitions.extend(dict(study=tag,arm=name,baseline_ending=x,model_ending=y,n=k)
                                   for (x,y),k in sorted(changes.items()))
            summary.append(dict(study=tag,arm=name,**metrics(v)))
        primary.append(dict(study=tag,**paired(arms['rule'],arms['dqn'])))
        for other,v in arms.items():
            if other!='dqn':
                comparisons.append(dict(study=tag,reference=other,**paired(v,arms['dqn'])))
        for flow in sorted({r['flow'] for r in arms['rule']}):
            x,y=([r for r in arms[n] if r['flow']==flow] for n in ('rule','dqn'))
            byflow.append(dict(study=tag,flow=flow,**paired(x,y)))
    prev=0.
    for i,v in enumerate(sorted(primary,key=lambda r:r['p'])):
        prev=max(prev,min(1.,v['p']*(len(primary)-i)));v['holm_p']=prev
    csvout('action_frequencies.csv',actions)
    csvout('outcome_transitions.csv',transitions)
    csvout('primary.csv',primary);csvout('comparisons.csv',comparisons);csvout('endings.csv',summary);csvout('flow.csv',byflow)
    (OUT/'sources.json').write_text(json.dumps(src,indent=1))
    fig,ax=plt.subplots(figsize=(8.4,4.3),layout='constrained')
    ax.axvline(0,color='#747474',linewidth=1)
    names=['Silhouette clearance','Waypoint cross-track error','Adaptive visual servo','Biplane midline tracking','Midline + flow recovery','Direct 12-action optical DQN']
    for i,r in enumerate(primary):
        delta=r['pp']
        ax.errorbar(delta,i,xerr=[[max(0,delta-r['ci_low'])],[max(0,r['ci_high']-delta)]],fmt='o',
                    color='#136a73',capsize=3)
        ax.annotate(f"{r['safe']} / {r['n']}",(r['ci_high'],i),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
    ax.set_yticks(range(len(names)),names);ax.invert_yaxis()
    ax.set_xlabel('Paired change in collision-free arrival (percentage points)')
    ax.set_xlim(min(-2,min(r['ci_low'] for r in primary)-1),max(r['ci_high'] for r in primary)+2.7)
    fig.savefig(OUT/'paired_arrivals.png',dpi=175);plt.close(fig)
    lines=['# 单团血管导航的配对验证','',
      '每行在同一批路线、同一场景种子和血流下比较原局部几何规则与开发集选定的 Double-DQN 权重。原高层路线、分叉阶段点、投放、场强上限和终止条件共用。首次碰撞结束，失败按该路线时限计入耗时。确认前按解剖与有序起终点去重。自适应跟踪与双视角中线两行共享同一确认集，其余各行采用不同确认集。各研究可共享血管分支。','',
      '|方案|规则到达|模型到达|救回 / 丢失|差值（百分点）|95% 区间|配对 p / Holm p|','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(['轮廓净空','上一阶段点横向偏差','自适应视觉伺服','双视角中线跟踪','中线跟踪与逆流绕行','中线观测直接选 12 动作'],primary):
        lines.append(f"|{name}|{r['baseline_safe']}/{r['n']}|{r['safe']}/{r['n']}|{r['gain']} / {r['loss']}|{r['pp']:+.2f}|{r['ci_low']:.2f} 至 {r['ci_high']:.2f}|{r['p']:.4g} / {r['holm_p']:.4g}|")
    lines+=['','区间按固定解剖分层，对配对路线重采样一万次。p 值来自双侧精确 McNemar 检验，另对六个系统相对原规则的比较作 Holm 校正。区间不包含重复训练或新解剖的不确定性。','',
            '## 中线跟踪与逆流绕行的消融','',
            '|策略|安全到达|碰撞|超时|失团|平均计分时间（s）|','|---|---:|---:|---:|---:|---:|']
    labels=dict(rule='原局部几何规则',dqn='训练后策略',prior='同结构、未训练的动作评分',
                lumen_rule='原动作评分与中线跟踪',matched_rule='原动作评分与中线跟踪、同一绕行动作接口',gate='增加学习的绕行启用条件',disabled='同一网络、关闭绕行动作模式')
    for name in ['rule','dqn','prior','lumen_rule','matched_rule','gate','disabled']:
        v=metrics(groups['flow_recovery'][name])
        lines.append(f"|{labels[name]}|{v['safe']}/{v['n']}|{v['collision']}|{v['timeout']}|{v['lost']}|{v['scored_s']:.2f}|")
    lines+=['','最后一组的动作仍由策略每次从 12 项中选择。正常前进、短进、后退和保持沿用原定义；停滞时八个侧向动作可以沿指定一侧绕行，并在越过目标轴向位置后向中心回切。前两个独立面板保留原动作与原底层跟踪。','',
            '两视图为仿真配准的局部健康管腔二值剪影，每幅 81 × 81 像素；粒子与团体运动使用延迟视觉检测。中线来自扫描前景两侧边缘，边缘截断时忽略该视角。动态图像中的真实血流、病变管壁和管内三维位置均未作为策略输入。监督信号与安全判定使用仿真真值。当前证据限于同一模拟器、单团和每个学习方案的一个训练种子。','',
            '训练回合分别为轮廓净空 512、横向偏差 1,024、中线与绕行 1,536；伺服和中线组复用横向偏差组冻结权重。训练全程使用自然终止的随机起终点。实验固定使用原有血流奖励，未对此轮新方法单独改变奖励。','',
            '逐路线原始输出见 sources.json，按血流拆分见 flow.csv，学习前后配对见 comparisons.csv，具体结局转移见 outcome_transitions.csv，12 个动作的使用次数见 action_frequencies.csv。']
    matched=groups['lumen']
    lines+=['','## 在同一批 768 条路线上区分跟踪与动作选择','',
        '|跟踪器与动作选择|安全到达|首次碰撞|超时|失团|平均计分秒数|','|---|---:|---:|---:|---:|---:|']
    for title,vv in [('原跟踪器与原规则',matched['rule']),('原跟踪器与冻结 DQN',groups['servo']['stock_dqn']),
                     ('自适应跟踪器与原规则',groups['servo']['same_tracker_rule']),('自适应跟踪器与冻结 DQN',groups['servo']['dqn']),
                     ('双视角中线跟踪与原规则',matched['same_tracker_rule']),('双视角中线跟踪与训练前评分',matched['prior']),
                     ('双视角中线跟踪与冻结 DQN',matched['dqn'])]:
        m=metrics(vv)
        lines.append(f"|{title}|{m['safe']}/{m['n']}|{m['collision']}|{m['timeout']}|{m['lost']}|{m['scored_s']:.2f}|")
    q=paired(matched['same_tracker_rule'],matched['dqn'])
    lines+=['',f"在同一中线跟踪器上，DQN 相对规则新救回 {q['gain']} 条，丢失 {q['loss']} 条，安全到达差值 {q['pp']:+.2f} 个百分点，95% 区间 {q['ci_low']:.2f} 至 {q['ci_high']:.2f}。"]
    gate=groups['flow_recovery']['gate']
    decisions=[r for r in gate if r['permit'] is not None]
    gs=json.loads((gate_root/'selection.json').read_text())
    secondary=[]
    for ref in ['rule','dqn','disabled','lumen_rule']:
        secondary.append(dict(reference=ref,**paired(groups['flow_recovery'][ref],gate)))
    csvout('gate_comparisons.csv',secondary)
    lines+=['','## 逆流绕行的触发条件','',
      f"用训练集的 {gs['encounters']} 个停滞回合对照同路线启用与禁用绕行的完整结局，根据曝光时可见的壁距、目标方向和运动状态学习第一次停滞时是否绕行。拟合前留出 {gs['validation']} 个样本选择启用阈值。计分将碰撞区别于超时。确认集有 {len(decisions)} 条路线出现触发机会，其中 {sum(r['permit'] for r in decisions)} 条启用绕行。该比较为预先增加的次要安全性分析。",'',
      'gate_comparisons.csv 对同一批路线比较启用条件、始终可绕行、禁用绕行和原规则。训练模型未使用确认集中的结果。']
    lines+=['','## 将局部几何直接用于 12 动作决策','',
        '直接动作组沿用原来的参考点、0.5 秒动作保持和原始低层跟踪。用 128 个训练回合将离散光学参考策略的动作评分拟合成线性初值，再用 512 个完整随机回合训练 Double-DQN 残差。部署时，双视角中线偏差、阶段线偏差、前一动作欠补偿量和粒子距离生成各候选动作特征。网络选择唯一执行的动作。欠补偿量保留了解析纠偏方向的先验。','',
        '|策略|到达|碰撞|超时|平均计分时间（s）|','|---|---:|---:|---:|---:|']
    for name,title in [('rule','原规则'),('teacher','离散光学参考策略'),('prior','只做示范拟合'),('dqn','拟合后做 Double-DQN 更新')]:
        v=metrics(groups['direct'][name])
        lines.append(f"|{title}|{v['safe']}/{v['n']}|{v['collision']}|{v['timeout']}|{v['scored_s']:.2f}|")
    mask_ablation=[]
    for name,file in [('dqn','dqn'),('same_tracker_rule','rule')]:
        base=read(BASE/'visual_lumen'/f'ablate_0.0_{file}.jsonl')
        mask_ablation.append(dict(arm=name,**paired(base,groups['lumen'][name])))
    csvout('midline_ablation.csv',mask_ablation)
    lines+=['','## 相同跟踪增益下的中线反馈','',
            '在主要中线对照出结果后补做消融，仅将两幅剪影推算的中线校正增益置零。其余跟踪增益、动作、冻结权重与 768 条路线保持一致。','',
            '|动作选择器|移除中线校正|启用中线校正|救回 / 丢失|','|---|---:|---:|---:|']
    for title,r in zip(('DQN','规则'),mask_ablation):
        lines.append(f"|{title}|{r['baseline_safe']}/{r['n']}|{r['safe']}/{r['n']}|{r['gain']} / {r['loss']}|")
    responsive=BASE/'responsive_optical_dqn'
    rs=json.loads((responsive/'selection.json').read_text())
    assert not rs['qualified']
    lines+=['','## 动作保持时间和幅度的开发集检查','',
        '保留 12 项动作，测试将保持时间从 0.5 s 改为 0.2 s、将侧偏从 0.35 mm 缩半，以及同时修改两项。距离可见粒子不足 0.9 mm 时保留完整侧偏。三个变体均沿用前一组冻结权重与原低层跟踪。','',
        '|设置|安全到达 / 128|首次碰撞|平均计分秒数|','|---|---:|---:|---:|']
    for short,title in [('short','缩短时间'),('fine','减小侧偏'),('short_fine','同时修改')]:
        safe,neg_coll,neg_time=rs['dev'][short]
        lines.append(f"|{title}|{safe}/128|{-neg_coll}|{-neg_time:.2f}|")
    lines+=['',f"开发集原规则到达 98/128，碰撞 12 次。提前设定的晋级标准为至少 {rs['criterion']['minimum_safe']}/128 到达、至多 {rs['criterion']['maximum_collisions']} 次碰撞。三个变体均未达到成功数门槛，其新确认面板未开启。",'',
            '## 可复查的录像','',
            '每例都复跑并核对结局、计分时间和全部 12 项动作的次数。局部二值剪影上以绿色标模拟血流、蓝色标控制命令。页面中血流仅用于解释结果。','',
            '[原规则碰撞，中线跟踪 DQN 到达](lumen_rescue.gif) · [原规则到达，新方法失败](lumen_regression.gif)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(primary)

if __name__=='__main__':
    main()
