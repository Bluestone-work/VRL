"""Run six separately logged RL workers and prospectively evaluate their frozen selections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_rl_variants as v
from scripts.v3 import train_camera_option_ddqn as old
from scripts.v3.report_camera_residual import paired

sim, exp, OUT = v.sim, v.exp, v.OUT
CTRL=('parent','passage','fixed','old_ddqn')
ZH=dict(cql='保守 Q 学习（CQL）',quantile='分位数 DQN（QR-DQN）',iql='隐式 Q 学习（IQL）',
        option_ppo='离散选项 PPO',residual_ppo='连续残差 PPO',paired_search='整回合交叉熵策略搜索',
        parent='上轮视觉主模型',passage='前进回报 CNN',fixed='固定切换规则',old_ddqn='上一轮 Double DQN')
HERE=Path(__file__).resolve()


def fresh_test(pool):
    used=old.panels.blocklists()
    def exclude(r):
        for key,seen in zip(old.panels.KEY,used):
            seen.add(key(r))
    for file in sorted(exp.nav.OUT.rglob('replication/cases.json'))+[sim.previous.OUT/'new_routes.json']:
        for row in exp.load(file):
            exclude(row)
    for file in (sim.cam.OUT/'cohorts.json',sim.previous.hist.OUT/'cohorts.json',sim.OUT/'cohorts.json'):
        for rows in exp.load(file).values():
            for row in rows:
                exclude(row)
    path=OUT/'new_routes.json'
    if path.exists():
        result=exp.load(path)
        for row in result:
            if any(key(row) in seen for key,seen in zip(old.panels.KEY,used)):
                raise ValueError('Overlapping test panel')
            exclude(row)
        if len(result)!=768:
            raise ValueError('Wrong panel size')
        return result
    result=[]
    j=6842000
    while len(result)<768:
        for row in pool.map(exp.route_info,range(j,j+192),chunksize=3):
            if any(key(row) in seen for key,seen in zip(old.panels.KEY,used)):
                continue
            exclude(row)
            result.append(row)
            if len(result)==768:
                break
        j+=192
    exp.save(path,result)
    return result


def batch(directory,pool,cases,mode,path,config,dest):
    result=directory/(dest+'.json')
    if not result.exists():
        jobs=[(r['index'],'test',mode,str(path) if path else None,config,False,0) for r in cases]
        rows=[r for r,_ in pool.map(v.rollout,jobs,chunksize=1)]
        exp.save(result,old.checked(rows,cases))
    return old.checked(exp.load(result),cases)


def run_arm(kind):
    # One independent Python process and a private three-worker simulation pool per variant.
    sim.cam.single_thread()
    torch.manual_seed(v.SEED)
    protocol=exp.load(OUT/'protocol.json')
    for source in (__file__,v.__file__, sim.__file__):
        assert sim.cam.digest(source)==protocol['sources'][Path(source).name]
    directory=OUT/kind
    directory.mkdir(exist_ok=True)
    cohort=exp.load(sim.OUT/'cohorts.json')
    train,val=cohort['train'],cohort['validation']
    base=old.checked(exp.load(sim.OUT/'validation/parent.json'),val)
    lockfile=directory/'selection.json'
    with ProcessPoolExecutor(max_workers=3,initializer=sim.cam.single_thread) as pool:
        if not lockfile.exists():
            exp.save(directory/'status.json',dict(status='training',pid=os.getpid()))
            if kind in ('iql','cql','quantile'):
                path=v.offline(kind,directory)
                configs={'iql':[0.,.35],'cql':[0.,.25],'quantile':[8,25]}[kind]
                choices=[(f'candidate_{j}',path,c) for j,c in enumerate(configs)]
            elif kind=='paired_search':
                choices=v.search(directory,pool,train)
            else:
                choices=v.ppo(kind,directory,pool,train)
            exp.save(directory/'status.json',dict(status='validating',pid=os.getpid()))
            scores={}
            for name,path,config in choices:
                rows=batch(directory,pool,val,kind,path,config,'val_'+name)
                scores[name]=exp.metrics(base,rows)
                print(kind,'validation',name,scores[name],flush=True)
            best=max(scores,key=lambda k:exp.ranking(scores[k]))
            _,path,config=next(c for c in choices if c[0]==best)
            lock=dict(selected=best,path=path.name if path else None,config=config,validation=scores,
                      score=scores[best],sha256=sim.cam.digest(path) if path else None,
                      protocol=sim.cam.digest(OUT/'protocol.json'))
            sim.cam.fix_json(lockfile,lock)
        lock=exp.load(lockfile)
        path=(directory/lock['path']) if lock['path'] else None
        assert lock['protocol']==sim.cam.digest(OUT/'protocol.json')
        if path:
            assert sim.cam.digest(path)==lock['sha256']
        exp.save(directory/'status.json',dict(status='selected',pid=os.getpid()))
        while not (OUT/'primary_selection.json').exists():
            time.sleep(5)
        exp.save(directory/'status.json',dict(status='testing',pid=os.getpid()))
        test=exp.load(OUT/'new_routes.json')
        batch(directory,pool,test,kind,path,lock['config'],'test')
    exp.save(directory/'status.json',dict(status='complete',pid=os.getpid(),routes=len(test)))
    print(kind,'complete',len(test),flush=True)


def controls(pool,cases):
    lock=exp.load(sim.OUT/'selection.json')
    weight,margin=lock['selected'].rsplit('_m',1)
    model=sim.OUT/(weight+'.pt')
    assert sim.cam.digest(model)==lock['sha256']
    folder=OUT/'controls'
    folder.mkdir(exist_ok=True)
    for name in CTRL:
        result=folder/(name+'.json')
        if not result.exists():
            mode='learned' if name=='old_ddqn' else name
            jobs=[(r['index'],'test',mode,str(model) if name=='old_ddqn' else None,float(margin),0) for r in cases]
            rows=[r for r,_ in pool.map(sim.rollout,jobs,chunksize=1)]
            exp.save(result,old.checked(rows,cases))
        old.checked(exp.load(result),cases)
        print('control',name,'complete',flush=True)


def holm(pairs):
    adjusted=0.
    for j,k in enumerate(sorted(pairs,key=lambda key:pairs[key]['mcnemar_p'])):
        adjusted=max(adjusted,min(1.,(len(pairs)-j)*pairs[k]['mcnemar_p']))
        pairs[k]['holm_p']=adjusted


def report(cases):
    lock={k:exp.load(OUT/k/'selection.json') for k in v.NAMES}
    primary=max(v.NAMES,key=lambda k:exp.ranking(lock[k]['score']))
    prospective=exp.load(OUT/'primary_selection.json')
    assert primary==prospective['primary']
    assert all(sim.cam.digest(OUT/k/'selection.json')==prospective['selections'][k] for k in v.NAMES)
    data={k:old.checked(exp.load(OUT/'controls'/(k+'.json')),cases) for k in CTRL}
    data.update({k:old.checked(exp.load(OUT/k/'test.json'),cases) for k in v.NAMES})
    comparisons={k:{b:paired(data[b],data[k]) for b in CTRL} for k in v.NAMES}
    # Two prespecified primary paired contrasts; the other learners are exploratory.
    main={b:dict(comparisons[primary][b]) for b in ('parent','old_ddqn')}
    holm(main)
    for b in CTRL:
        holm({k:comparisons[k][b] for k in v.NAMES})
    other={b:dict(comparisons[primary][b]) for b in ('passage','fixed')}
    holm(other)
    exp.save(OUT/'summary.json',dict(primary=primary,primary_contrasts=main,additional_controls=other,
                                     all_contrasts=comparisons,validation=lock))
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow([*exp.ID,*[k+'_'+q for k in data for q in ('ending','actual_s')]])
        for i,r in enumerate(cases):
            w.writerow([*(r[k] for k in exp.ID),*(data[k][i][q] for k in data for q in ('ending','actual_s'))])
    lines=['# 六种强化学习血管导航策略','',
           f"同一验证集预选的主变体为 {ZH[primary]}。正式测试在另外 768 条去重路线执行。",'',
           '| 方法 | 安全到靶 | 碰撞 | 超时 | 出界 | 对原主模型救回 / 丢失 | 对原主模型净差（百分点） |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k,rows in data.items():
        m=paired(data['parent'],rows)
        lines.append(f"| {ZH[k]} | {m['safe']} | {m['collision']} | {m['timeout']} | {m['lost']} | {m['rescues']} / {m['losses']} | {m['pp']:+.2f} |")
    lines+=['','| 预选主变体的对照 | 救回 / 丢失 | 配对差（百分点） | 95% 区间 | 精确 McNemar p | Holm p | 共同成功到达时间差（秒） |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for k,m in {**main,**other}.items():
        lo,hi=m['ci95_pp']
        lines.append(f"| {ZH[k]} | {m['rescues']} / {m['losses']} | {m['pp']:+.2f} | {lo:+.2f} 至 {hi:+.2f} | {m['mcnemar_p']:.4g} | {m['holm_p']:.4g} | {m['common_time_change_s']:+.2f} |")
    lines+=['','前两项为确认性比较，两项检验做 Holm 校正；后两项为补充对照并单独校正。各配对区间为单项路线重采样区间。'
             '完整统计另给出每个变体相对同一对照的六项校正，防止测试后挑最高分夸大结果。','',
             '前三种离线算法复用同一批 24,493 次真实仿真选项转移，各做 4,500 次梯度更新。两种 PPO 各用 576 个完整在线回合更新六轮。'
             '连续残差 PPO 在冻结主模型的参考位移上叠加有界修正。交叉熵搜索按同路线的整回合救回及丢失优化六个反馈系数，'
             '每代有 24 条训练路线、七个候选和一个零修正对照，共三代。所有执行策略使用相机、稀疏标记和历史控制信息。'
             '每种方法训练一次，九种解剖模板共用，训练预算不同。','',
             '[训练协议](protocol.json) · [逐路线结局](paired_cases.csv) · [检验与配对区间](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


def supervisor():
    OUT.mkdir(exist_ok=True)
    stream=(OUT/'.supervisor.lock').open('a')
    fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (sim.OUT/'summary.json').exists():
        raise RuntimeError('Finish and audit the preceding paired experiment first')
    with ProcessPoolExecutor(max_workers=12,initializer=sim.cam.single_thread) as pool:
        cases=fresh_test(pool)
    sim.cam.fix_json(OUT/'protocol.json',dict(variants=v.NAMES,seed=v.SEED,route_sha=sim.cam.digest(OUT/'new_routes.json'),
        training_validation=sim.cam.digest(sim.OUT/'cohorts.json'),previous_selection=sim.cam.digest(sim.OUT/'selection.json'),
        replay={f.name:sim.cam.digest(f) for f in sorted(sim.OUT.glob('replay_*.npz'))},
        sources={Path(f).name:sim.cam.digest(f) for f in (__file__,v.__file__,sim.__file__)},
        comparison='Select each config and the primary variant by rescues minus 1.5 losses on validation against model_3, ties fewer losses then shorter scored time. Test 768 fresh cases. Two primary contrasts vs model_3 and frozen Double DQN, Holm-adjust both. Additional controls passage CNN and fixed rule. Other five comparisons exploratory; six-way Holm per control in full table.',
        workers_per_variant=3,confirmation_routes=len(cases),drive_limit_mm_s=1.50,nominal_reference_interval_s=.5))
    def spawn(name,attempt):
        directory=OUT/name
        directory.mkdir(exist_ok=True)
        with (directory/'run.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',str(HERE),'--arm',name],stdout=f,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        print('launch',name,child.pid,'attempt',attempt,flush=True)
        return child
    procs={k:spawn(k,1) for k in v.NAMES}
    exp.save(OUT/'processes.json',dict(supervisor=os.getpid(),arms={k:p.pid for k,p in procs.items()}))
    with ProcessPoolExecutor(max_workers=3,initializer=sim.cam.single_thread) as pool:
        controls(pool,cases)
    # Freeze the overall ranking before allowing any learner to enter confirmation.
    tries={k:1 for k in v.NAMES}
    while not all((OUT/k/'selection.json').exists() for k in v.NAMES):
        for k,p in tuple(procs.items()):
            if p.poll() is not None and not (OUT/k/'selection.json').exists():
                if tries[k]>=2:
                    raise RuntimeError(f'{k} stopped before validation selection; see its run.log')
                tries[k]+=1
                procs[k]=spawn(k,tries[k])
        time.sleep(5)
    locks={k:exp.load(OUT/k/'selection.json') for k in v.NAMES}
    primary=max(v.NAMES,key=lambda k:exp.ranking(locks[k]['score']))
    sim.cam.fix_json(OUT/'primary_selection.json',dict(primary=primary,
                     selections={k:sim.cam.digest(OUT/k/'selection.json') for k in v.NAMES}))
    print('primary locked before confirmation',primary,flush=True)
    failed=[]
    for k,p in procs.items():
        if p.wait()!=0:
            retry=spawn(k,2)
            if retry.wait()!=0:
                failed.append(k)
    if failed:
        exp.save(OUT/'status.json',dict(status='failed',arms=failed))
        raise RuntimeError(f'Variants failed: {failed}')
    report(cases)
    exp.save(OUT/'status.json',dict(status='complete',routes=len(cases),variants=6))
    print('complete',OUT/'REPORT.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=v.NAMES)
    arg=parser.parse_args()
    run_arm(arg.arm) if arg.arm else supervisor()
