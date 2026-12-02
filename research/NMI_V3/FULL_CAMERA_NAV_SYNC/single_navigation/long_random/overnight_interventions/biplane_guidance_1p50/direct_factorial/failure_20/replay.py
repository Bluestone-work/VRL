"""Replay twenty stratified failures and single-decision counterfactuals."""
from pathlib import Path
from collections import Counter
from itertools import groupby
from multiprocessing import get_context
import csv, gzip, json, sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in HERE.parents if (p/'scripts/v3').is_dir())))
from scripts.v3.audit_biplane_factorial import exp, ARMS, ROOT, OUT, JunctionAudit

LABEL = dict(zip(ARMS, ['基线','下一点','图像候选','组合']))
FLOW = dict(weak='弱',strong='强',pulse='脉动',jump='阶跃')
END = dict(collision='碰撞',timeout='超时',lost='出界',success='成功')
PHASE = dict(unseen='尚未到达最近分叉',entered='已进入分叉、尚未出叉',wrong='首次走错出口后',correct='首次正确出叉后',no_fork='无内部分叉')

def choose():
    groups = [['unseen','correct','particle','timeout','lost'],['entered','wrong','no_fork','particle','timeout'],
              ['correct','entered','hold_aligned','timeout','lost'],['unseen','wrong','no_fork','timeout','lost']]
    rng = np.random.default_rng(11302)
    used = set()
    anatomy, flows = Counter(), Counter()
    result = []
    for arm, kinds in zip(ARMS, groups):
        rows = json.loads((ROOT/f'forks_dqn_{arm}/confirm.json').read_text())
        with (OUT/f'{arm}_forks.csv').open() as f:
            audits = {int(a['index']):a for a in csv.DictReader(f)}
        for kind in kinds:
            candidates = []
            for r in rows:
                a=audits[r['index']]
                if r['index'] in used or r['ending']=='success': continue
                if kind=='particle': match=r['particle'] and not r['wall']
                elif kind=='hold_aligned': match=r['ending']=='timeout' and int(a['repeat_hold_aligned'])>=5
                elif kind in ('lost','timeout'): match=r['ending']==kind
                else: match=a['wall_phase']==kind and not r['particle']
                if match: candidates.append(r)
            rng.shuffle(candidates)
            r=min(candidates,key=lambda c:(anatomy[c['anatomy']],flows[c['flow']]))
            anatomy[r['anatomy']]+=1; flows[r['flow']]+=1; used.add(r['index'])
            result.append((arm,r,kind,audits[r['index']]))
    assert len(used)==20
    return result

def simulate(job, override=None):
    arm,r,kind,prior=job
    row, team, flow=exp.nav.random_route(r['index'],'test')
    i=int(team[-1]); _,graph=exp.nav.scene_graph(json.dumps(row['task'],sort_keys=True))
    route=row['paths'][i]; audit=JunctionAudit(graph,route,i)
    folder=ROOT/f'forks_dqn_{arm}'; epoch=json.loads((folder/'selection.json').read_text())['episodes']
    policy=exp.load_net(arm,str(folder/f'{arm}_forks_{epoch}.pt'))
    frames=[]; steps=[]; masks=[]; j=0
    def model(h,m):
        nonlocal j
        q=policy(h,m)
        if override and j==override[0]:
            assert np.allclose(q[0].numpy(),override[2],atol=1.e-5)
            q=q.clone(); q[0,override[1]]=q.max()+1
        j+=1
        return q
    def candidates(_,moves,goal,pos):
        audit.candidates(i,moves,goal,pos)
        audit.goal=goal.copy()
    def decision(t,_,h,a,k):
        with torch.no_grad():
            q=policy(torch.from_numpy(h[None]),torch.ones(1,12,dtype=torch.bool))[0].tolist()
        old=audit.counts.copy()
        audit.decision(t,i,h,a,k)
        frames.append(dict(t=round(t,5),a=int(a),stage=k,goal=audit.goal.tolist(),estimate=audit.pos.tolist(),
                           candidates=audit.moves.tolist(),q=q,aligned_repeat=audit.counts['repeat_hold_aligned']>old['repeat_hold_aligned']))
        masks.append(np.packbits(audit.masks).tobytes().hex())
    def physics(env,info,geo,vel):
        audit.physics(env,info,geo,vel)
        _,rad,off,_=env.transport.coordinates(env.positions_mm[:2],env.edges[:2],env.solution)
        steps.append(dict(t=round(float(env.elapsed_s),5),p=env.positions_mm[i].tolist(),remain=float(geo[i]),
                          flow_speed=float(np.linalg.norm(vel[i])),gap=float(rad[i]-off[i]-env.body_radius[i]),
                          exit=int(env.exit_node[i]),wall=bool(info['wall_contact_s'][i]>0),
                          particle=bool(info['particle_contact_s'][i]>0 or info['particle_collision_events'][i]>0)))
    def command(t,ep,est,requests,cmd,done):
        if len(steps)==0:
            audit.start=ep.env.positions_mm[i].copy()
        frames[-1]['last_cmd_norm']=float(np.linalg.norm(cmd))
    sensor=exp.NextStageInputs() if arm in exp.LOOKAHEAD_ARMS else exp.DirectWaypointInputs()
    callbacks={} if override else dict(on_candidates=candidates,on_decision=decision,on_wall_view=audit.view,on_physics=physics,on_command=command)
    res,_,_=exp.nav.episode(row,flow,team,'dqn',12,model,exp.nav.SEED+r['index'],first_contact_ends=True,
                            visual_features=sensor,active_speed_mm_s=1.5,image_guidance='forks',
                            candidate_transform=exp.image_guided_moves if arm in exp.IMAGE_ARMS else None,**callbacks)
    if override:
        assert j>override[0]
        return dict(action=override[1],ending=res['ending'],elapsed=round(res['elapsed_s'],4),wall=res['wall_s']>0,particle=res['particle_events']>0 or res['particle_s']>0)
    assert res['ending']==r['ending'] and res['action_counts'][i]==r['action_counts'] and sum(f['aligned_repeat'] for f in frames)==int(prior['repeat_hold_aligned'])
    assert audit.wall_phase==prior['wall_phase'] and np.isclose(res['elapsed_s'],steps[-1]['t'],atol=.0001)
    hold_runs=[list(g) for holding,g in groupby(range(len(frames)),lambda k:frames[k]['a']==11) if holding]
    longest=max(hold_runs,key=len,default=[])
    pivot=(longest[0] if r['ending'] in ('timeout','lost') and len(longest)>=2 else len(frames)-1)
    return dict(arm=arm,ref=r,category=kind,prior=prior,epoch=epoch,elapsed=res['elapsed_s'],deadline=res['deadline_s'],
                frames=frames,steps=steps,start=audit.start.tolist(),length=row['length_mm'][i],route=graph.points[route].tolist(),
                nodes=route,forks=audit.nodes,states=audit.states,hold_run=len(longest),pivot=pivot,mask=masks[pivot])

def alternative(job):
    case,pivot,action,q=job
    return simulate(case,(pivot,action,q))

def main():
    torch.set_num_threads(1)
    cases=choose()
    with get_context('fork').Pool(12) as pool:
        records=pool.map(simulate,cases)
        tasks=[]
        for case,v in zip(cases,records):
            p=v['pivot']; f=v['frames'][p]
            tasks.extend((case,p,a,f['q']) for a in range(12) if a!=f['a'])
        variants=pool.map(alternative,tasks,chunksize=1)
    for j,v in enumerate(records):
        v['alternatives']=variants[j*11:(j+1)*11]
        print(j+1,v['arm'],v['ref']['index'],v['category'],round(v['elapsed'],2),v['hold_run'],sum(a['ending']=='success' for a in v['alternatives']))
    with gzip.open(HERE/'replays.json.gz','wt',encoding='utf8') as out:
        json.dump(records,out,ensure_ascii=False,separators=(',',':'))

if __name__=='__main__': main()
