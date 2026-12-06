"""Freeze and test camera world-model planning against the exact frozen RL experts."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_world_model as wm
from scripts.v3.report_camera_residual import paired

rp=wm.replay
exp,sim,OUT=rp.exp,rp.sim,rp.OUT
CONFIGS={'one_half':(1,.5),'two_half':(2,.5),'two_full':(2,1.)}
LABELS=dict(qr='上轮 QR-DQN',ppo='上轮视觉 PPO',mix='固定等权平均',q_only='新动作集的无世界模型 Q 学习',world='世界模型规划')


def confirmation(pool):
    keys=rp.prior.old.panels.KEY
    used=rp.prior.old.panels.blocklists()
    def add(rows):
        for r in rows:
            for key,seen in zip(keys,used):
                seen.add(key(r))
    manifests=set(exp.nav.OUT.rglob('new_routes.json')) | set(exp.nav.OUT.rglob('replication/cases.json'))
    for file in sorted(manifests | {rp.PPO.parent/'confirmation_cases.json'}):
        add(exp.load(file))
    for base in (sim.OUT,sim.cam.OUT,sim.previous.hist.OUT):
        for group in exp.load(base/'cohorts.json').values():
            add(group)
    path=OUT/'cases.json'
    if path.exists():
        rows=exp.load(path)
        for key,s in zip(keys,used):
            ids=set(map(key,rows))
            assert len(ids)==len(rows)==768 and not ids&s
        return rows
    rows=[]
    j=7691000
    while len(rows)<768:
        for row in pool.map(exp.route_info,range(j,j+192),chunksize=3):
            if any(key(row) in seen for key,seen in zip(keys,used)):
                continue
            add([row])
            rows.append(row)
            if len(rows)==768:
                break
        j+=192
    exp.save(path,rows)
    return rows


def evaluation(pool,cases,stage,name,arm,config=None):
    folder=OUT/stage
    folder.mkdir(exist_ok=True)
    path=folder/(name+'.json')
    if not path.exists():
        raw=pool.map(rp.rollout,[(r['index'],'test',arm,config) for r in cases],chunksize=1)
        rows=rp.prior.old.checked([r for r,_ in raw],cases)
        exp.save(path,rows)
    data=rp.prior.old.checked(exp.load(path),cases)
    print(stage,name,sum(r['ending']=='success' for r in data),flush=True)
    return data


def report(data):
    comparisons={k:paired(rows,data['world']) for k,rows in data.items() if k!='world'}
    main={k:dict(comparisons[k]) for k in ('qr','q_only')}
    rp.prior.holm(main)
    pred=exp.load(OUT/'prediction_audit.json')
    lock=exp.load(OUT/'selection.json')
    n=len(data['qr'])
    counts=wm.np.sum([r['options'] for r in data['world']],axis=0).tolist()
    exp.save(OUT/'summary.json',dict(primary=main,all_comparisons=comparisons,
             no_model_vs_qr=paired(data['qr'],data['q_only']),fixed_mix_vs_qr=paired(data['qr'],data['mix']),
             planning_options=counts,selection=lock['selected'],diagnostics=pred['ensemble']))
    with (OUT/'paired_cases.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow([*exp.ID,*[k+'_'+m for k in data for m in ('ending','actual_s')]])
        for i,r in enumerate(data['world']):
            w.writerow([*(r[k] for k in exp.ID),*(data[k][i][m] for k in data for m in ('ending','actual_s'))])
    m=main['qr']
    doc=['# 相机世界模型能否进一步改善血管导航','',
         f"在 {n} 条新路线，冻结 QR-DQN 到靶 {m['before']} 条，使用世界模型规划后到靶 {m['safe']} 条。救回 {m['rescues']} 条，丢失 {m['losses']} 条。",'',
         '| 同一批路线 | 安全到靶 | 碰撞 | 超时 | 出界 | 相对 QR-DQN 救回 / 丢失 |',
         '|---|---:|---:|---:|---:|---:|']
    for k,rows in data.items():
        m=exp.metrics(data['qr'],rows)
        doc.append(f"| {LABELS[k]} | {m['safe']}/{n} | {m['collision']} | {m['timeout']} | {m['lost']} | {m['rescues']} / {m['losses']} |")
    doc+=['','| 规划相对各对照 | 增益（百分点） | 配对 95% 区间 | 双侧精确 McNemar p | Holm p | 保留原成功路线 | 共同成功到达时间差（秒） |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for k,m in comparisons.items():
        adj=f"{main[k]['holm_p']:.4g}" if k in main else '补充比较'
        doc.append(f"| {LABELS[k]} | {m['pp']:+.2f} | {m['ci95_pp'][0]:+.2f} 至 {m['ci95_pp'][1]:+.2f} | {m['mcnemar_p']:.4g} | {adj} | {m['retained']}/{m['before']} | {m['common_time_change_s']:+.2f} |")
    d=pred['ensemble']
    b=pred['persistence']
    doc+=['','## 预测与规划的实现','',
          f"采集 1,280 条训练路线的 {pred['transitions_total']:,} 次真实仿真选项转移。1120 条拟合，160 条按完整路线留出检查预测。三个神经网络分别按训练路线有放回采样。输入为当前与上一次相机特征、上次控制选项，每个模型同时估计下一次相机特征、局部回报、持续时间以及继续、成功、碰撞、超时、出界的概率。末次观测没有有效的下一状态，只训练其回报和结局。训练和规划均没有原始图像生成目标。",'',
          f"留出集共 {pred['transitions']} 次转移、{pred['collisions']} 次终末碰撞。标准化观测 MAE 为 {d['state_mae_scaled']:.3f}，保持当前观测为 {b['state_mae_scaled']:.3f}。局部回报 MAE 为 {d['dense_reward_mae']:.3f}，按动作取训练平均值为 {b['dense_reward_mae']:.3f}。预测结局的平均负对数似然为 {d['terminal_nll']:.3f}，按动作使用历史频率为 {b['terminal_nll']:.3f}。碰撞平均精确率（AP）为 {d['collision_auprc']:.3f}，动作频率对照为 {b['collision_auprc']:.3f}。",'',
          f"从三个动作中选择：沿用 QR-DQN、执行两种策略参考位移的等权平均、执行 PPO。以 256 条验证路线在三种规划设置中选定 {lock['selected']}，先冻结再测试。每次规划最多推演两个选项，使用无模型分位数 Q 网络评估末端价值，并按模型间的相对价值分歧折减得分。新 Q 网络用相同数据和动作集训练；关闭模型推演即可测量规划的独立贡献。测试中的三种动作选择次数依次为 {counts}。",'',
          '两项预先指定的主比较为世界模型对冻结 QR-DQN、对使用相同数据和动作的无模型 Q 学习，报告 Holm 校正。其余比较为描述性。配对置信区间按路线重采样 50,000 次。实验只有一个规划训练配置种子，三个动力学成员属于同一集成。所有路线来自原九种解剖模板，执行沿用相机输入、1.50 mm/s 主动速度上限、0.5 秒名义参考更新周期和首次接触即失败条件。','',
          '[协议](protocol.json) · [模型预测误差](prediction_audit.json) · [冻结记录](selection.json) · [逐路线结果](paired_cases.csv) · [统计](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(doc)+'\n')


def main():
    sim.cam.single_thread()
    while len(list(OUT.glob('replay_*.npz')))<10:
        time.sleep(8)
    train=exp.load(sim.OUT/'cohorts.json')['train']
    records=sum((exp.load(p.with_suffix('.json')) for p in sorted(OUT.glob('replay_*.npz'))),[])
    rp.prior.old.checked(records,train)
    with ProcessPoolExecutor(max_workers=18,initializer=sim.cam.single_thread) as pool:
        cases=confirmation(pool)
    val=exp.load(sim.OUT/'cohorts.json')['validation']
    sim.cam.fix_json(OUT/'protocol.json',dict(method='Three trajectory-bootstrap action-conditioned transition models, short-horizon MPC with distributional Q terminal value and relative-advantage ensemble disagreement.',
        baseline='Frozen QR-DQN and online_6 PPO, plus fixed equal blend and matched model-free Q on the new three-option replay.',
        configs=CONFIGS,controls=['qr','ppo','mix','q_only'],primary=['world versus qr','world versus q_only'],
        design='Select on 256 validation cases by rescues minus 1.5 losses vs QR. Always test selected model in 768 fresh cases. Exact two-sided McNemar with Holm across two primary comparisons.',
        seed=wm.SEED,confirmation=sim.cam.digest(OUT/'cases.json'),sources={Path(f).name:sim.cam.digest(f) for f in (__file__,wm.__file__,rp.__file__,rp.QR,rp.PPO)},
        data={f.name:sim.cam.digest(f) for f in sorted(OUT.glob('replay_*.npz'))},collection=sim.cam.digest(OUT/'collection.json')))
    wm.fit()
    with ProcessPoolExecutor(max_workers=19,initializer=sim.cam.single_thread,mp_context=get_context('spawn')) as pool:
        baseline=rp.prior.old.checked(exp.load(rp.v.OUT/'quantile/val_candidate_0.json'),val)
        scores={}
        for name,config in CONFIGS.items():
            arm=evaluation(pool,val,'validation',name,'world',config)
            scores[name]=exp.metrics(baseline,arm)
        best=max(scores,key=lambda name:exp.ranking(scores[name]))
        sim.cam.fix_json(OUT/'selection.json',dict(selected=best,validation=scores,weights=sim.cam.digest(OUT/'models.pt'),
                         protocol=sim.cam.digest(OUT/'protocol.json')))
        print('frozen',best,scores[best],flush=True)
        data={k:evaluation(pool,cases,'test',k,k,CONFIGS[best] if k=='world' else None)
              for k in ('qr','ppo','mix','q_only','world')}
    report(data)


if __name__=='__main__':
    main()
