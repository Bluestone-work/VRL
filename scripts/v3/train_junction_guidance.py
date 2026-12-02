"""Matched-budget route / reward comparison on a fixed simultaneous-release panel."""
import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import run_full_navigation as runner
from scripts.v3.full_navigation_episode import episode, scene_graph, model
from scripts.v3.full_navigation_panel import OUT, PROFILES
from scripts.v3.local_camera_pilot import update, ppo_update
from marl.v3.junction_guidance import stage_guides

DEST=OUT/'junction_guidance'
ARMS=('original','fork','fork_reward')
SEEDS=(41,73)
BUDGET=400


def panel_rows(arms_to_run=ARMS):
    source=json.loads((OUT/'panel.json').read_text())
    arms={}
    for arm in arms_to_run:
        panel=copy.deepcopy(source)
        for rows in panel.values():
            for row in rows:
                if arm!='original':
                    _,g=scene_graph(json.dumps(row['task'],sort_keys=True))
                    plans=[stage_guides(g,p) for p in row['paths']]
                    row['keys']=[k for k,_ in plans]
                    row['exit_stations']=[e for _,e in plans]
                row['reward_design'] = {
                    'fork_reward': 'stage_stable', 'fork_bc_reward': 'stage_stable',
                    'fork_current': 'current_preview', 'fork_bc_current': 'current_preview',
                    'fork_safety': 'safety_preview', 'fork_bc_safety': 'safety_preview',
                }.get(arm, 'original')
        arms[arm]=panel
    return arms


def demo(job):
    row,flow=job
    items=[]
    def record(t,i,h,a,key):
        items.append((h.copy(),a))
    episode(row,flow,'pair','rule',12,None,0,on_decision=record)
    return items


def imitate(net,method,seed,items):
    rng=np.random.default_rng(seed)
    x,y=zip(*items)
    x=torch.as_tensor(np.stack(x));y=torch.as_tensor(y)
    freq=torch.bincount(y,minlength=12)
    weights=(freq.max()/freq.clamp_min(1)).sqrt().clamp(max=6.)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    for _ in range(160):
        ix=rng.integers(len(y),size=128)
        out=net(x[ix],torch.ones((len(ix),12),dtype=torch.bool))
        logits=out[0] if method=='ppo' else out
        loss=torch.nn.functional.cross_entropy(logits,y[ix],weight=weights)
        opt.zero_grad();loss.backward();opt.step()


def learn(pool,panels,prefix='',methods=('dqn','ppo')):
    demos=[]
    demo_arm=next((arm for arm in panels if arm in ('fork_bc_reward','fork_bc_current','fork_bc_safety')),None)
    if demo_arm:
        jobs=[(r,f) for r in panels[demo_arm]['train'] for f in ('weak','pulse')]
        demos=[item for b in pool.map(demo,jobs) for item in b]
        counts=np.bincount([a for _,a in demos],minlength=12)
        (DEST/'demonstrations.json').write_text(json.dumps(dict(episodes=len(jobs),counts=counts.tolist())))

    learners={}
    for arm in panels:
        for method in methods:
            for seed in SEEDS:
                torch.manual_seed(seed)
                net=model(method,12)
                if arm==demo_arm:
                    imitate(net,method,seed,demos)
                learners[arm,method,seed]=(net,copy.deepcopy(net),torch.optim.Adam(net.parameters(),
                    lr=.001 if method=='dqn' else .0003),[],np.random.default_rng(seed))
    with (DEST/(prefix+'train.jsonl')).open('w') as log:
        for rd in range(1,7):
            jobs=[];labels=[]
            for key,(net,*_) in learners.items():
                arm,m,s=key
                rows=panels[arm]['train']
                weights={k:v.detach().numpy() for k,v in net.state_dict().items()}
                for j in range(6):
                    row=rows[(6*(rd-1)+j)%len(rows)]
                    flow=('weak','strong','pulse')[(rd+j)%3]
                    team=('pair','single0','pair','single1')[(rd+j)%4]
                    jobs.append((row,flow,team,m,s,rd,j,weights));labels.append(key)
            grouped={k:[] for k in learners}
            for key,(_,_,bs,logs) in zip(labels,pool.imap(runner.collect,jobs)):
                grouped[key].extend(bs)
                for r in logs:
                    log.write(json.dumps(dict(r,arm=key[0]))+'\n')
            for (arm,m,s),(net,target,opt,replay,rng) in learners.items():
                batches=grouped[arm,m,s]
                if m=='ppo':
                    ppo_update(net,opt,batches,rng,epochs=4,batch_size=64,clip=.2,entropy_weight=.01)
                else:
                    for b in batches:
                        replay.extend(b)
                    update(net,target,opt,replay,rng,120)
                if rd in (3,6):
                    torch.save(net.state_dict(),DEST/f'{arm}_{m}_{s}_{rd}.pt')
            log.flush()
            print('training round',rd,flush=True)


@runner.lru_cache(maxsize=36)
def network(arm,m,s,rd):
    net=model(m,12)
    net.load_state_dict(torch.load(DEST/f'{arm}_{m}_{s}_{rd}.pt',map_location='cpu',weights_only=True))
    return net.eval()


def replay(job):
    arm,row,m,s,rd,flow=job
    prev={};switch=0;n=0;risk_sw=0;guard_n=0
    def choose(t,i,h,a,k):
        nonlocal switch,n,risk_sw,guard_n
        if i in prev:
            n+=1;switch+=int(a!=prev[i])
            x=h[-1];hazard=(x[13:21].min()<.35 or x[21:56:7].any() or (x[56] and np.linalg.norm(x[57:60])<3.))
            if hazard:
                guard_n+=1;risk_sw+=int(a!=prev[i])
        prev[i]=a
    r,_,tr=episode(row,flow,'pair',m,12,network(arm,m,s,rd),s,on_decision=choose,trace=True)
    cmds=tr[:,9:12];norm=np.linalg.norm(cmds,axis=1)
    active=(norm[:-1]>.1)&(norm[1:]>.1)
    sharp=active & (np.sum(cmds[:-1]*cmds[1:],axis=1)<.5*norm[:-1]*norm[1:])
    return dict(r,arm=arm,seed=s,epoch=rd,switches=switch,comparable=n,hazard_switch=risk_sw,hazard_n=guard_n,
                sharp=int(sharp.sum()),cmd_pairs=int(active.sum()))


def evaluate(pool,panels,prefix='',methods=('dqn','ppo')):
    pairs=[(arm,m,s) for arm in panels for m in methods for s in SEEDS]
    jobs=[(a,r,m,s,e,f) for a,m,s in pairs for r in panels[a]['validation'] for e in (3,6) for f in ('weak','pulse')]
    val=list(pool.imap_unordered(replay,jobs))
    (DEST/(prefix+'validation.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in val))
    selected={}
    for a,m,s in pairs:
        def rank(e):
            g=[v for v in val if (v['arm'],v['method'],v['seed'],v['epoch'])==(a,m,s,e)]
            return tuple(np.mean([v[k] for v in g])*sign for k,sign in [('safe',1),('success',1),('conflict',-1),('time_s',-1),('wall_s',-1)])
        selected[a,m,s]=max((3,6),key=rank)
    (DEST/(prefix+'selected.json')).write_text(json.dumps({'_'.join(map(str,k)):v for k,v in selected.items()},indent=2))
    jobs=[(a,r,m,s,selected[a,m,s],f) for a,m,s in pairs for r in panels[a]['test'] for f in PROFILES]
    with (DEST/(prefix+'test.jsonl')).open('w') as log:
        for r in pool.imap_unordered(replay,jobs):
            log.write(json.dumps(r)+'\n');log.flush()
    print('paired test complete',len(jobs),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    runner.FRAME_BUDGET=BUDGET
    DEST.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--demonstrations',action='store_true')
    design=parser.add_mutually_exclusive_group()
    design.add_argument('--current-reward',action='store_true')
    design.add_argument('--safety-ablation',action='store_true')
    parser.add_argument('--methods',nargs='+',choices=['dqn','ppo'],default=['dqn','ppo'])
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    if args.current_reward or args.safety_ablation:
        name='current' if args.current_reward else 'safety'
        DEST=DEST/(name+'_preview')
        DEST.mkdir(exist_ok=True)
        arms=(('fork_bc_' if args.demonstrations else 'fork_')+name,)
    else:
        arms=('fork_bc_reward',) if args.demonstrations else ARMS
    panels=panel_rows(arms)
    prefix='demo_' if args.demonstrations else ''
    (DEST/(prefix+'panels.json')).write_text(json.dumps(panels))
    with mp.get_context('fork').Pool(args.workers) as pool:
        learn(pool,panels,prefix,args.methods)
        evaluate(pool,panels,prefix,args.methods)
