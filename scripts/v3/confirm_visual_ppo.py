"""Online full-episode PPO of a visual actor, with prospective paired attribution."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import student_camera_ppo as local
from scripts.v3.report_camera_residual import paired

prev,sim,cam,exp,OUT=local.prev,local.sim,local.cam,local.exp,local.OUT
SEED=74239


def cases(pool):
    used=prev.old.panels.blocklists()
    def exclude(rows):
        for row in rows:
            for key,seen in zip(prev.old.panels.KEY,used):
                seen.add(key(row))
    for path in exp.nav.OUT.rglob('new_routes.json'):
        exclude(exp.load(path))
    for path in exp.nav.OUT.rglob('replication/cases.json'):
        exclude(exp.load(path))
    for path in (sim.previous.hist.OUT/'cohorts.json',cam.OUT/'cohorts.json',sim.OUT/'cohorts.json'):
        for rows in exp.load(path).values():
            exclude(rows)
    for path in sim.previous.hist.OUT.glob('states_*.json'):
        exclude(exp.load(path))
    path=OUT/'confirmation_cases.json'
    if path.exists():
        rows=exp.load(path)
        for key,seen in zip(prev.old.panels.KEY,used):
            keys={key(r) for r in rows}
            if len(keys)!=768 or keys&seen:
                raise ValueError('Confirmation identities overlap')
        return rows
    j=7194000
    rows=[]
    while len(rows)<768:
        for row in pool.map(exp.route_info,range(j,j+192),chunksize=3):
            if any(key(row) in seen for key,seen in zip(prev.old.panels.KEY,used)):
                continue
            exclude([row])
            rows.append(row)
            if len(rows)==768:
                break
        j+=192
    exp.save(path,rows)
    return rows


def update(path,initial,batch,device):
    actor=cam.ActorCritic().to(device)
    actor.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    anchor=cam.ActorCritic().to(device)
    anchor.load_state_dict(torch.load(initial,map_location=device,weights_only=True))
    x,s=batch['image'],batch['state']
    with torch.no_grad():
        ids=torch.arange(len(s),device=device).split(512)
        old=torch.cat([actor(x[i],s[i])[0] for i in ids])
        ref=torch.cat([anchor(x[i],s[i])[0] for i in ids])
        oldp=-.5*((batch['action']-old)/cam.STD).square().sum(1)
        adv=batch['advantage']
        adv=(adv-adv.mean())/adv.std().clamp_min(1.e-6)
    opt=torch.optim.AdamW(actor.parameters(),lr=3.5e-5)
    for _ in range(3):
        for i in torch.randperm(len(s),device=device).split(384):
            mu,value=actor(x[i],s[i])
            logp=-.5*((batch['action'][i]-mu)/cam.STD).square().sum(1)
            ratio=(logp-oldp[i]).clamp(-6.,6.).exp()
            ppo=-torch.minimum(ratio*adv[i],ratio.clamp(.86,1.14)*adv[i]).mean()
            keep=(local.clipped_reference(s[i],mu)-local.clipped_reference(s[i],ref[i])).square().sum(1).mean()
            loss=ppo+.15*F.smooth_l1_loss(value,batch['returns'][i])+1.6*keep
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),.65)
            opt.step()
    return actor


def train(pool,rows,initial,device):
    path=initial
    for step in range(1,7):
        dest=OUT/f'online_{step}.pt'
        if not dest.exists():
            part=rows[(step-1)*96:step*96]
            jobs=[(r['index'],'train','explore',str(path),SEED+step) for r in part]
            results=list(pool.map(cam.run_episode,jobs,chunksize=1))
            summary=prev.old.checked([r for r,_ in results],part)
            batch={k:torch.from_numpy(np.concatenate([d[k] for _,d in results])).to(device) for k in results[0][1]}
            updated=update(path,initial,batch,device)
            sim.previous.run.save_weights(updated,dest)
            exp.save(OUT/f'train_{step}.json',summary)
            print('full episode PPO round',step,'transitions',len(batch['state']),flush=True)
        path=dest


def write_report(rows,weights,results):
    names=list(results)
    scores={k:paired(results[k],results['online']) for k in ('parent','local','six')}
    controls=('parent',) if weights['initializer']==sim.PARENT.name else ('parent','local')
    main={k:dict(scores[k]) for k in controls}
    prev.holm(main)
    decision=all(r['pp']>0 and r['holm_p']<.05 and r['ci95_pp'][0]>0 for r in main.values())
    exp.save(OUT/'summary.json',dict(confirmation=scores,primary=main,demonstrated_online_increment=decision,
             weights=weights,selection=exp.load(OUT/'online_selection.json')))
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow([*exp.ID,*[k+'_'+m for k in names for m in ('ending','actual_s')]])
        for i,r in enumerate(rows):
            w.writerow([*(r[key] for key in exp.ID),*(results[k][i][m] for k in names for m in ('ending','actual_s'))])
    labels={'parent':'原主模型 model_3','local':'仅局部模型回报 PPO','online':'完整回合 PPO','six':'六变体验证预选策略'}
    doc=['# 双目视觉策略的完整回合 PPO','',
         '原模型基础上，先用 1,920 个训练场景中 63,488 个双目观测做局部预训练。对每个观测采样两个对称动作，使用相同近似动力学与真值几何评估 0.5 秒回报，以配对优势及 PPO 裁剪目标更新相机网络。该阶段的分支终点固定，属于短时动作学习。另用 576 条训练路线做六轮完整回合 PPO，实际执行采样动作，按推进与终端奖惩计算广义优势。仅在训练端用真实路径信息。','',
         f"256 条验证路线分别选定局部和在线检查点。观察到早期局部模型验证退步后，在新训练开始前将 model_3 纳入起点选择。在线阶段实际从 {weights['initializer']} 开始。主比较是在线模型对原主模型；起点与原主模型不同时，将起点列为第二项主比较并做 Holm 校正。报告局部模型及六变体主候选的配对结果。训练采一组新种子，独立确认限于既有九种仿真解剖模板。" ,'',
         '| 768 条新路线 | 安全到靶 | 碰撞 | 超时 | 出界 | 对原模型救回 / 丢失 |',
         '|---|---:|---:|---:|---:|---:|']
    for k in names:
        m=exp.metrics(results['parent'],results[k])
        doc.append(f"| {labels[k]} | {m['safe']} | {m['collision']} | {m['timeout']} | {m['lost']} | {m['rescues']} / {m['losses']} |")
    doc+=['','| 完整回合模型对照 | 净差（百分点） | 配对 95% 区间 | 救回 / 丢失 | 精确 p | Holm p | 共同成功到达时间差（秒） |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for k in scores:
        r=scores[k]
        adj=f"{main[k]['holm_p']:.4g}" if k in main else '探索性'
        doc.append(f"| {labels[k]} | {r['pp']:+.2f} | {r['ci95_pp'][0]:+.2f} 至 {r['ci95_pp'][1]:+.2f} | {r['rescues']} / {r['losses']} | {r['mcnemar_p']:.4g} | {adj} | {r['common_time_change_s']:+.2f} |")
    doc+=['','[冻结与验证](online_selection.json) · [逐路线结果](paired_cases.csv) · [完整统计](summary.json)']
    if (OUT/'initializer_correction.json').exists():
        doc+=['','原始协议的起点哈希字段误记了局部候选的哈希。登记时的源码与验证记录可核实，训练实际读取的是 model_3.pt，文件标识与更正后的哈希见[起点核验记录](initializer_correction.json)。']
    (OUT/'REPORT.md').write_text('\n'.join(doc)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    cam.single_thread()
    torch.manual_seed(SEED)
    while not (OUT/'selection.json').exists():
        time.sleep(10)
    lock=exp.load(OUT/'selection.json')
    local_weight=OUT/(lock['checkpoint']+'.pt')
    assert cam.digest(local_weight)==lock['sha256']
    # A pretrained proposal must earn its place as the PPO initialization on validation.
    local_score=lock['validation'][lock['checkpoint']]['score']
    initial=local_weight if local_score>0 else sim.PARENT
    cohort=exp.load(sim.OUT/'cohorts.json')
    ctx=__import__('multiprocessing').get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=cam.single_thread,mp_context=ctx) as pool:
        test=cases(pool)
        protocol=dict(source=cam.digest(__file__),initial_sha256=cam.digest(initial),
                     initial_name=initial.name,local_validation_score=local_score,seed=SEED,train='six batches of 96 routes, on-policy Gaussian camera actions, GAE and clipped PPO; full sim contact terminal',
                     training_routes=[r['index'] for r in cohort['train'][576:1152]],checkpoints=[3,6],
                     confirm_sha=cam.digest(OUT/'confirmation_cases.json'),primary='Full-episode PPO versus model_3. Additional comparison vs its initializer if distinct, Holm across distinct primary controls. Local-only and six-arm winner as paired references.')
        record_file=OUT/'online_protocol.json'
        correction_file=OUT/'initializer_correction.json'
        if record_file.exists() and correction_file.exists():
            # Keep the original registration immutable. Validate its documented metadata
            # correction before reusing the existing weights and confirmation rows.
            note=exp.load(correction_file)
            assert cam.digest(record_file)==note['original_protocol_sha256']
            assert initial.name==note['actual_initializer'] and cam.digest(initial)==note['actual_initializer_sha256']
            original=exp.load(record_file)
            corrected=dict(original,source=protocol['source'],initial_sha256=cam.digest(initial))
            assert corrected==protocol and original['source']==note['registered_source_sha256']
        else:
            cam.fix_json(record_file,protocol)
        device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        train(pool,cohort['train'][576:1152],initial,device)
        parents=exp.load(sim.OUT/'validation/parent.json')
        stats={}
        for step in (3,6):
            path=OUT/f'online_{step}.pt'
            rows=local.evaluate(pool,cohort['validation'],OUT/'validation',path.stem,path)
            stats[path.stem]=exp.metrics(parents,rows)
        best=max(stats,key=lambda k:exp.ranking(stats[k]))
        weight=OUT/(best+'.pt')
        cam.fix_json(OUT/'online_selection.json',dict(selected=best,validation=stats,sha256=cam.digest(weight),
                     protocol=cam.digest(OUT/'online_protocol.json')))
        results={}
        for k,f in [('parent',sim.PARENT),('local',local_weight),('online',weight)]:
            results[k]=local.evaluate(pool,test,OUT/'test',k,f)
            print('confirmation',k,exp.metrics(results['parent'],results[k]),flush=True)
        while not (prev.OUT/'primary_selection.json').exists():
            time.sleep(10)
        winner=exp.load(prev.OUT/'primary_selection.json')
        kind=winner['primary']
        assert cam.digest(prev.OUT/kind/'selection.json')==winner['selections'][kind]
        six=exp.load(prev.OUT/kind/'selection.json')
        p=(prev.OUT/kind/six['path']) if six['path'] else None
        if p:
            assert cam.digest(p)==six['sha256']
        results['six']=prev.batch(OUT/'test',pool,test,kind,p,six['config'],'six')
    write_report(test,dict(online=weight.name,initializer=initial.name,local=local_weight.name,six=kind),results)


if __name__=='__main__':
    main()
