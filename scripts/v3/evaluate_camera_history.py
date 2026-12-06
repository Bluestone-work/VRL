"""Freeze optical history policies by validation and test against the exact previous actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_motion_history as hist
from scripts.v3.report_camera_residual import paired

cam, exp, run, OUT = hist.cam, hist.exp, hist.run, hist.OUT


def cohorts(pool):
    path=OUT/'cohorts.json'
    excluded=run.panels.blocklists()
    old=(exp.load(exp.OUT/'replication/cases.json')+exp.load(cam.OUT/'replication/cases.json')
         +sum(exp.load(cam.OUT/'cohorts.json').values(),[]))
    for r in old:
        for key,seen in zip(run.panels.KEY,excluded):
            seen.add(key(r))
    saved=exp.load(path) if path.exists() else None
    result={}
    for name,size,j in [('validation',256,5325000),('test',768,5389000)]:
        if saved:
            rows=saved[name]
            if len(rows)!=size:
                raise ValueError('Incomplete panel')
            for r in rows:
                for key,seen in zip(run.panels.KEY,excluded):
                    if key(r) in seen:
                        raise ValueError('Reused route identity')
                    seen.add(key(r))
        else:
            rows=[]
            while len(rows)<size:
                for r in pool.map(exp.route_info,range(j,j+192),chunksize=3):
                    if any(key(r) in seen for key,seen in zip(run.panels.KEY,excluded)):
                        continue
                    rows.append(r)
                    for key,seen in zip(run.panels.KEY,excluded):
                        seen.add(key(r))
                    if len(rows)==size:
                        break
                j+=192
        result[name]=rows
    if not saved:
        exp.save(path,result)
    return result


def evaluate(pool, cohort, split, name):
    folder=OUT/split
    folder.mkdir(exist_ok=True)
    path=folder/(name+'.json')
    if not path.exists():
        if name=='parent':
            jobs=[(p['index'],'test','actor',str(hist.PARENT),0) for p in cohort]
            data=[r for r,_ in pool.map(cam.run_episode,jobs,chunksize=2)]
        else:
            filename=str(OUT/(name+'.pt'))
            jobs=[(p['index'],'test',filename,name.startswith('history'),False) for p in cohort]
            data=[r for r,_ in pool.map(hist.rollout,jobs,chunksize=2)]
        exp.save(path,data)
    data=exp.load(path)
    if any(any(p[k]!=r[k] for k in exp.ID) for p,r in zip(cohort,data,strict=True)):
        raise ValueError('Unpaired route identity')
    return data


def analysis(base, policy, single, lock, baseline_val, policy_val):
    compare=paired(base,policy)
    ablate=paired(single,policy)
    matched=paired(base,single)
    flows={k:paired([r for r in base if r['flow']==k],[r for r in policy if r['flow']==k])
           for k in sorted({r['flow'] for r in base})}
    table=dict(primary=compare, history_vs_single=ablate, single_vs_parent=matched, by_flow=flows)
    exp.save(OUT/'summary.json',table)
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([*exp.ID,'parent','single','history'])
        for a,b,c in zip(base,single,policy,strict=True):
            writer.writerow([*(a[k] for k in exp.ID),a['ending'],b['ending'],c['ending']])
    method='选用双目三帧卷积网络。训练时根据已知运动方程，用梯度优化推进、避壁和避开粒子三项短时回报；部署时直接用相机估计选取三维转向修正。'
    doc=['# 相机运动历史与血管导航','',method,'',
         f"对照为上一轮冻结的 model_3。新方案在 256 条验证路线上由 {sum(r['ending']=='success' for r in baseline_val)} 条提升/变化至 "
         f"{sum(r['ending']=='success' for r in policy_val)} 条。按预先固定的标准选定 {lock['selected']} 并冻结权重。",'',
         '| 独立测试，768 条 | 安全到靶 | 碰撞 | 超时 | 出界 | 相对上轮救回 / 丢失 |',
         '|---|---:|---:|---:|---:|---:|']
    for label,rows in [('上轮 model_3',base),('本轮单帧对照',single),('本轮三帧策略',policy)]:
        r=exp.metrics(base,rows)
        doc.append(f"| {label} | {r['safe']} | {r['collision']} | {r['timeout']} | {r['lost']} | {r['rescues']} / {r['losses']} |")
    doc+=['','| 比较 | 净差（百分点） | 配对 95% 区间 | McNemar 双侧 p |',
          '|---|---:|---:|---:|']
    for label,r in [('三帧对上轮（主比较）',compare),('单帧对上轮',matched),('三帧对同阶段单帧',ablate)]:
        low,high=r['ci95_pp']
        doc.append(f"| {label} | {r['pp']:+.2f} | {low:+.2f} 至 {high:+.2f} | {r['mcnemar_p']:.4g} |")
    doc+=['','## 训练方法与对照','',
          '- 三帧方案输入当前和前两次决策的双目分割图、相机估计位移和历史参考位移。新网络从旧网络初始化，新历史输入的初始权重为零。',
          '- 训练中同时变换两幅相机投影和三维矢量的坐标，用反射与视角轴交换扩充训练数据。采集 1920 个训练回合，包含三轮随策略变化的轨迹。两组在相同训练样本、增强和目标函数下继续训练。',
          '- 在 0.2、0.5 和 0.9 秒计算近壁、近粒子和前进代价。0.5 秒以后的预测假设暂时延续参考方向。执行仍每五个控制步重看图像。精确血管几何和真实血流只用于训练代价和测试计分。',
          '- 该方法使用深度 CNN 和基于模型的直接策略优化，无专家动作标签。旧模型中的价值头没有参与本轮训练，未使用 PPO 或 DQN 的更新。',
          '- 主比较为预先指定的三帧策略与上轮模型。另两项为探索性消融。置信区间由 50,000 次配对路线重采样估计；验证、测试起终点组合和场景种子互斥。仅训练一组新随机种子，限于原有解剖模板和仿真设置。',
          f"",'[训练协议](protocol.json) · [验证及冻结记录](selection.json) · [配对明细](paired_cases.csv) · [完整统计](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(doc)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=('baseline','final'),default='final')
    ap.add_argument('--workers',type=int,default=16)
    a=ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=cam.single_thread) as pool:
        p=cohorts(pool)
        val=evaluate(pool,p['validation'],'validation','parent')
        if a.phase=='baseline':
            evaluate(pool,p['test'],'test','parent')
            return
        candidates=[f'history_{i}' for i in range(1,4)]
        vals={k:evaluate(pool,p['validation'],'validation',k) for k in candidates}
        stats={k:exp.metrics(val,r) for k,r in vals.items()}
        winner=max(candidates,key=lambda k:exp.ranking(stats[k]))
        control=winner.replace('history','single')
        lock=dict(selected=winner,control=control,validation=stats,hashes={k:cam.digest(OUT/(k+'.pt')) for k in (winner,control)},
                  cohort_sha256=cam.digest(OUT/'cohorts.json'),parent_sha256=cam.digest(hist.PARENT))
        cam.fix_json(OUT/'selection.json',lock)
        print('validation selected',winner,stats[winner],flush=True)
        base=evaluate(pool,p['test'],'test','parent')
        policy=evaluate(pool,p['test'],'test',winner)
        single=evaluate(pool,p['test'],'test',control)
    used=sum(p.values(),[])
    for key in run.panels.KEY:
        test_ids={key(r) for r in used}
        for file in OUT.glob('states_*.json'):
            assert not test_ids.intersection(key(r) for r in exp.load(file))
    analysis(base,policy,single,lock,val,vals[winner])


if __name__=='__main__':
    main()
