"""Prospective independent replication of the six-arm validation winner versus model_3."""
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import confirm_visual_ppo as extra
from scripts.v3.report_camera_residual import paired

prev,exp,sim=extra.prev,extra.exp,extra.sim
OUT=prev.OUT/'replication'


def main():
    sim.cam.single_thread()
    OUT.mkdir(exist_ok=True)
    primary=exp.load(prev.OUT/'primary_selection.json')
    winner=primary['primary']
    lock=exp.load(prev.OUT/winner/'selection.json')
    assert sim.cam.digest(prev.OUT/winner/'selection.json')==primary['selections'][winner]
    weight=(prev.OUT/winner/lock['path']) if lock['path'] else None
    if weight:
        assert sim.cam.digest(weight)==lock['sha256']
    with ProcessPoolExecutor(max_workers=8,initializer=sim.cam.single_thread) as pool:
        cases=extra.cases(pool)
        # This is the same independent confirmation panel that the additional PPO experiment
        # will consume. Its controls are identical deterministic rollouts and can be shared.
        held=exp.load(prev.OUT/'new_routes.json')
        for key in prev.old.panels.KEY:
            assert len(set(map(key,cases+held)))==len(cases)+len(held)
        sim.cam.fix_json(OUT/'protocol.json',dict(primary=winner,
            before_first_candidates_completed=not any((prev.OUT/k/'test.json').exists() for k in prev.v.NAMES)
                 if not (OUT/'protocol.json').exists() else exp.load(OUT/'protocol.json')['before_first_candidates_completed'],
            comparison='primary repeated frozen RL versus model_3 on a second, disjoint panel; paired test and paired stratified pooled CI, each panel reported; no search over test outcomes.',
            hashes={f.name:sim.cam.digest(f) for f in (prev.OUT/'primary_selection.json',
                extra.OUT/'confirmation_cases.json',sim.PARENT,Path(__file__))},weight_sha256=lock['sha256']))
        resultdir=extra.OUT/'test'
        resultdir.mkdir(exist_ok=True)
        for arm in ('six','parent'):
            path=resultdir/(arm+'.json')
            if not path.exists():
                if arm=='six':
                    jobs=[(r['index'],'test',winner,str(weight) if weight else None,lock['config'],False,0) for r in cases]
                    rows=[r for r,_ in pool.map(prev.v.rollout,jobs,chunksize=1)]
                else:
                    rows=list(pool.map(extra.local.episode,[(r['index'],'test',sim.PARENT) for r in cases],chunksize=1))
                prev.old.checked(rows,cases)
                temporary=OUT/(arm+'.json')
                exp.save(temporary,rows)
                if path.exists():
                    assert rows==exp.load(path)
                else:
                    os.link(temporary,path)
            print('independent replay done',arm,flush=True)
    a,b=[prev.old.checked(exp.load(resultdir/(k+'.json')),cases) for k in ('parent','six')]
    r=paired(a,b)
    exp.save(OUT/'replication_result.json',r)
    print('replication',r,flush=True)
    while not (prev.OUT/'summary.json').exists():
        time.sleep(10)
    data=[exp.load(prev.OUT/'controls/parent.json'), exp.load(prev.OUT/winner/'test.json')]
    s=paired(*data)
    all_pairs=paired(data[0]+a,data[1]+b)
    import numpy as np
    rng=np.random.default_rng(77821)
    effects=[]
    for panel in (s,r):
        wins,losses,n=panel['rescues'],panel['losses'],panel['n']
        counts=rng.multinomial(n,np.array([wins,losses,n-wins-losses])/n,50000)
        effects.append(counts[:,0]-counts[:,1])
    all_pairs['ci95_pp']=np.quantile(np.sum(effects,axis=0)*100/all_pairs['n'],[.025,.975]).tolist()
    exp.save(OUT/'summary.json',dict(primary=winner,first=s,replication=r,pooled=all_pairs))
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel',*exp.ID,'model_3','rl','parent_actual_s','rl_actual_s'])
        for j,(x,y) in enumerate([data,(a,b)],1):
            for p,q in zip(x,y,strict=True):
                w.writerow([j,*(p[k] for k in exp.ID),p['ending'],q['ending'],p['actual_s'],q['actual_s']])
    doc=['# 冻结强化学习策略的独立复测','',
         f"仅按六组在验证集上的预登记标准选出 {prev.ZH[winner]}。首次候选测试产生结果前，冻结同一模型独立复测。"
         "执行只用相机与控制历史，比较使用相同速度上限和碰撞终止条件。两批的起终点组合、场景种子互斥。",'',
         '| 测试批次 | 原模型安全到靶 | RL 安全到靶 | 救回 / 丢失 | 原成功保留 | 净差（百分点） | 95% 配对区间 | 精确 McNemar p | 共同成功到达时间差（秒） |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in (('首批',s),('独立复测',r),('两批合并',all_pairs)):
        doc.append(f"| {name} | {m['before']}/{m['n']} | {m['safe']}/{m['n']} | {m['rescues']} / {m['losses']} | {m['retained']}/{m['before']} | {m['pp']:+.2f} | {m['ci95_pp'][0]:+.2f} 至 {m['ci95_pp'][1]:+.2f} | {m['mcnemar_p']:.4g} | {m['common_time_change_s']:+.2f} |")
    doc+=['','| 结局（原模型 → RL） | 碰撞 | 超时 | 出界 |','|---|---:|---:|---:|']
    for label,(left,right) in zip(('首批','独立复测'),(data,(a,b))):
        counts=[[sum(z['ending']==k for z in group) for k in ('collision','timeout','lost')] for group in (left,right)]
        doc.append('| '+label+' | '+' | '.join(f'{u} → {v}' for u,v in zip(*counts))+' |')
    doc+=['','合并区间在各批内部按路线有放回重采样 50,000 次。复测检验是事先选定的单项比较，首批检验的多重校正见六变体报告。'
          '样本均来自相同的九种既有解剖模板，只训练一次该网络。','',
          '[验证冻结](../primary_selection.json) · [复测协议](protocol.json) · [逐路线明细](paired_cases.csv) · [统计结果](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(doc)+'\n')


if __name__=='__main__':
    main()
