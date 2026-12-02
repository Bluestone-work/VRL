"""Single released cluster, balanced route/flow exposure, matched reward retraining."""
import argparse
import copy
import json
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import run_full_navigation as runner
from scripts.v3.evaluate_forward_reference import StandardForward
from scripts.v3.full_navigation_episode import episode, model
from scripts.v3.full_navigation_panel import OUT, PROFILES
from scripts.v3.local_camera_pilot import ppo_update, update
from scripts.v3.train_junction_guidance import SEEDS, panel_rows

DEST = OUT / 'single_navigation'
ROUNDS = 15
BATCHES = 8
STEPS = 400
ARMS = ('fork_reward', 'fork_current')
TEAMS = ('single0', 'single1')
METHODS = ('dqn', 'ppo')
CHECKPOINTS = (5, 10, 15)


def record(file, row):
    file.write(json.dumps(row) + '\n')


def check_single(row):
    i = TEAMS.index(row['team'])
    assert row['release_s'][i] == 0. and row['release_s'][1-i] is None
    assert not any(row['action_counts'][1-i]) and row['violation_s'] == 0.


def collect(pool, panels):
    # Each block contains every training route and stationary/pulsatile flow exactly once.
    order = list(product(range(len(panels[ARMS[0]]['train'])), TEAMS, ('weak', 'strong', 'pulse')))
    schedule = []
    generator = np.random.default_rng(210)
    while len(schedule) < ROUNDS*BATCHES:
        schedule.extend(order[i] for i in generator.permutation(len(order)))
    learners = {}
    for arm, method, seed in product(panels, METHODS, SEEDS):
        torch.manual_seed(seed)
        net = model(method, 12)
        target = copy.deepcopy(net)
        opt = torch.optim.Adam(net.parameters(), lr=.0003 if method == 'ppo' else .001)
        learners[arm, method, seed] = net, target, opt, [], np.random.default_rng(seed)
        torch.save(net.state_dict(), weight_file(arm, method, seed, 0))
    with (DEST/'train.jsonl').open('w') as episodes, (DEST/'updates.jsonl').open('w') as updates:
        for rd in range(1, ROUNDS+1):
            jobs, labels = [], []
            for key, (net, *_) in learners.items():
                arm, m, s = key
                weights = {k:v.detach().numpy() for k,v in net.state_dict().items()}
                for j in range(BATCHES):
                    r, team, flow = schedule[(rd-1)*BATCHES+j]
                    jobs.append((panels[arm]['train'][r], flow, team, m, s, rd, j, weights))
                    labels.append(key)
            grouped = {key:[] for key in learners}
            for key, (_, _, batches, logs) in zip(labels, pool.imap(runner.collect, jobs)):
                grouped[key].extend(batches)
                for row in logs:
                    check_single(row)
                    record(episodes, dict(row, arm=key[0]))
            for key, (net, target, opt, replay, rng) in learners.items():
                arm, m, s = key
                before = torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()
                if m == 'ppo':
                    count = ppo_update(net,opt,grouped[key],rng,epochs=4,batch_size=64,clip=.2,entropy_weight=.01)
                else:
                    for b in grouped[key]:
                        replay.extend(b)
                    count = 120
                    update(net,target,opt,replay,rng,count)
                delta = float((torch.nn.utils.parameters_to_vector(net.parameters()).detach()-before).norm())
                assert np.isfinite(delta) and delta > 0
                record(updates,dict(arm=arm,method=m,seed=s,round=rd,steps=STEPS*BATCHES,optimizer_steps=count,weight_delta_l2=delta))
                if rd in CHECKPOINTS:
                    torch.save(net.state_dict(),weight_file(arm,m,s,rd))
            episodes.flush()
            updates.flush()
            print('trained',rd,flush=True)


def weight_file(arm, method, seed, rd):
    return DEST/f'{arm}_{method}_{seed}_r{rd}.pt'


@lru_cache(maxsize=48)
def load(arm, method, seed, rd):
    net = model(method,12)
    net.load_state_dict(torch.load(weight_file(arm,method,seed,rd),weights_only=True,map_location='cpu'))
    return net.eval()


def replay(job):
    arm,row,team,flow,method,seed,rd = job
    if method == 'forward':
        net = StandardForward()
    elif method == 'rule':
        net = None
    else:
        net = load(arm,method,seed,rd)
    r,_,_ = episode(row,flow,team,'dqn' if method=='forward' else method,12,net,seed)
    check_single(r)
    return dict(r,arm=arm,method=method,seed=seed,round=rd)


def run_jobs(pool,jobs,filename):
    rows = []
    with (DEST/filename).open('w') as f:
        for row in pool.imap_unordered(replay, jobs):
            record(f,row)
            rows.append(row)
        f.flush()
    return rows


def rank(rows):
    return tuple(sum(r[k] for r in rows)*sign/len(rows) for k,sign in
                 [('safe',1),('success',1),('wall_s',-1),('time_s',-1)])


def evaluate(pool,panels):
    keyset = list(product(panels,METHODS,SEEDS))
    jobs = [(a,r,t,f,m,s,e) for a,m,s in keyset for r in panels[a]['validation']
            for t in TEAMS for f in ('weak','strong','pulse') for e in (0,*CHECKPOINTS)]
    val = run_jobs(pool,jobs,'validation.jsonl')
    chosen = {}
    for a,m,s in keyset:
        q = [v for v in val if (v['arm'],v['method'],v['seed'])==(a,m,s)]
        chosen[a,m,s] = max(CHECKPOINTS,key=lambda e: rank([v for v in q if v['round']==e]))
    (DEST/'selected.json').write_text(json.dumps({'_'.join(map(str,k)):v for k,v in chosen.items()},indent=2))
    jobs = [(a,r,t,f,m,s,e) for (a,m,s),e in chosen.items() for r in panels[a]['test'] for t in TEAMS for f in PROFILES]
    run_jobs(pool,jobs,'test.jsonl')
    if METHODS == ('candidate_dqn',):
        # Both seeds start with exactly the same action ranking from the deterministic prior.
        init_jobs = [(a,r,t,f,'candidate_dqn',SEEDS[0],0) for a in panels
                     for r in panels[a]['test'] for t in TEAMS for f in PROFILES]
        run_jobs(pool,init_jobs,'initial_test.jsonl')
    print('single tests',len(jobs),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=18)
    parser.add_argument('--baselines',action='store_true')
    variants=parser.add_mutually_exclusive_group()
    variants.add_argument('--candidate-dqn',action='store_true')
    variants.add_argument('--bounded-dqn',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    runner.FRAME_BUDGET=STEPS
    runner.ROUNDS=ROUNDS
    if args.candidate_dqn or args.bounded_dqn:
        variant='bounded_dqn' if args.bounded_dqn else 'candidate_dqn'
        DEST=DEST/variant
        METHODS=(variant,)
        ARMS=('fork_current',)
    DEST.mkdir(parents=True,exist_ok=True)
    panels=panel_rows(ARMS)
    with get_context('fork').Pool(args.workers) as pool:
        if args.baselines:
            for split in ('validation','test'):
                flows=('weak','strong','pulse') if split=='validation' else PROFILES
                jobs=[('reference',r,t,f,m,0,0) for r in panels[ARMS[0]][split] for t in TEAMS for f in flows for m in ('forward','rule')]
                run_jobs(pool,jobs,split+'_baselines.jsonl')
        else:
            (DEST/'panels.json').write_text(json.dumps(panels))
            collect(pool,panels)
            evaluate(pool,panels)
