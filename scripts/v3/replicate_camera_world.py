"""Independent replication of the frozen world planner, QR and matched ablations."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_camera_world_model as study

exp,sim,rp=study.exp,study.sim,study.rp
OUT=study.OUT/'replication'


def fresh(pool):
    keys=rp.prior.old.panels.KEY
    blocked=rp.prior.old.panels.blocklists()
    def add(r):
        for key,values in zip(keys,blocked):
            values.add(key(r))
    files=set(exp.nav.OUT.rglob('new_routes.json'))|set(exp.nav.OUT.rglob('replication/cases.json'))
    for f in sorted((files|{study.OUT/'cases.json',rp.PPO.parent/'confirmation_cases.json'})-{OUT/'cases.json'}):
        for r in exp.load(f):
            add(r)
    for base in (sim.OUT,sim.cam.OUT,sim.previous.hist.OUT):
        for group in exp.load(base/'cohorts.json').values():
            for r in group:
                add(r)
    path=OUT/'cases.json'
    if path.exists():
        data=exp.load(path)
        for key,blocked_values in zip(keys,blocked):
            ids=set(map(key,data))
            assert len(ids)==len(data)==768 and not ids&blocked_values
        return data
    rows=[]
    j=7873000
    while len(rows)<768:
        for row in pool.map(exp.route_info,range(j,j+192),chunksize=3):
            if any(key(row) in s for key,s in zip(keys,blocked)):
                continue
            add(row)
            rows.append(row)
            if len(rows)==768:
                break
        j+=192
    exp.save(path,rows)
    return rows


def main():
    sim.cam.single_thread()
    OUT.mkdir(exist_ok=True)
    selection=exp.load(study.OUT/'selection.json')
    assert selection['weights']==sim.cam.digest(study.OUT/'models.pt')
    first=exp.load(study.OUT/'summary.json')
    with ProcessPoolExecutor(max_workers=20,initializer=sim.cam.single_thread) as pool:
        rows=fresh(pool)
        sim.cam.fix_json(OUT/'protocol.json',dict(after='Initiated after observing 641 vs 631 vs 638 vs 640, no changes to weights or settings.',
            primary='World versus frozen QR and vs the matched Q planner-off. Exact paired McNemar, Holm for the two replication comparisons. Fixed equal blend secondary; pooled analyses descriptive.',
            panel=sim.cam.digest(OUT/'cases.json'),selection=sim.cam.digest(study.OUT/'selection.json'),source=sim.cam.digest(__file__),
            plan=selection['selected'],dependencies={Path(f).name:sim.cam.digest(f) for f in (study.__file__,study.wm.__file__,rp.__file__,rp.QR,rp.PPO,study.OUT/'models.pt')}))
        policy={}
        for arm in ('world','qr','q_only','mix'):
            policy[arm]=study.evaluation(pool,rows,'replication',arm,arm,study.CONFIGS[selection['selected']] if arm=='world' else None)
    before={k:exp.load(study.OUT/'test'/(k+'.json')) for k in policy}
    comparisons={k:study.paired(policy[k],policy['world']) for k in policy if k!='world'}
    rp.prior.holm({k:comparisons[k] for k in ('qr','q_only')})
    pooled={}
    import numpy as np
    for k in comparisons:
        p=study.paired(before[k]+policy[k],before['world']+policy['world'])
        rng=np.random.default_rng(51781)
        draws=[]
        for m in (first['all_comparisons'][k],comparisons[k]):
            wins,losses,n=m['rescues'],m['losses'],m['n']
            sample=rng.multinomial(n,np.array([wins,losses,n-wins-losses])/n,50000)
            draws.append(sample[:,0]-sample[:,1])
        p['ci95_pp']=np.quantile(np.sum(draws,axis=0)*100/p['n'],[.025,.975]).tolist()
        pooled[k]=p
    exp.save(OUT/'summary.json',dict(replication=comparisons,pooled=pooled))
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel',*exp.ID,*[k+'_'+m for k in policy for m in ('ending','actual_s')]])
        for j,data in enumerate((before,policy),1):
            for i,r in enumerate(data['world']):
                w.writerow([j,*(r[k] for k in exp.ID),*(v[i][m] for v in data.values() for m in ('ending','actual_s'))])
    lines=['# 世界模型规划的独立复测','',
           '观察首批结果后，锁定原世界模型、Q 网络、风险参数和控制接口，在第二批 768 条全新仿真路线复测。两组主比较沿用世界模型对 QR-DQN、同模型关闭推演；两项双侧精确 McNemar 检验在各批内分别做 Holm 校正。固定等权混合为补充对照。','',
           '| 同批比较 | 对照到靶 | 规划到靶 | 救回 / 丢失 | 净增（百分点） | 配对 95% 区间 | 精确 p | Holm p | 共同成功的时间差（秒） |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,records in [('首批',first['all_comparisons']),('独立复测',comparisons),('合并描述',pooled)]:
        for k in ('qr','q_only','mix'):
            m=records[k]
            adj=first['primary'][k]['holm_p'] if label=='首批' and k in first['primary'] else m.get('holm_p')
            adjtxt='—' if adj is None else f'{adj:.4g}'
            lines.append(f"| {label}对{study.LABELS[k]} | {m['before']}/{m['n']} | {m['safe']}/{m['n']} | {m['rescues']} / {m['losses']} | {m['pp']:+.2f} | {m['ci95_pp'][0]:+.2f} 至 {m['ci95_pp'][1]:+.2f} | {m['mcnemar_p']:.4g} | {adjtxt} | {m['common_time_change_s']:+.2f} |")
    lines+=['','| 独立复测 | 到靶 | 碰撞 | 超时 | 出界 |','|---|---:|---:|---:|---:|']
    for k,data in policy.items():
        m=exp.metrics(policy['qr'],data)
        lines.append(f"| {study.LABELS[k]} | {m['safe']} | {m['collision']} | {m['timeout']} | {m['lost']} |")
    lines+=['','合并区间在两批内分别做 50,000 次配对路线重采样；合并检验为描述性。九种解剖模板与原仿真相同，未独立重训策略。','',
            '[复测前冻结](protocol.json) · [逐路线记录](paired_cases.csv) · [完整统计](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
