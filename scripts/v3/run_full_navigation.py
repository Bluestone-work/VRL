"""Train matched-budget full-route visual DQN/IPPO, select on validation, run paired evaluations."""
import argparse
import copy
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.v3.full_navigation_episode import episode, model
from scripts.v3.full_navigation_panel import OUT, SEEDS, PROFILES
from scripts.v3.local_camera_pilot import OUT as OLD, line, update, ppo_update

ROUNDS=6
FRAME_BUDGET=240
METHODS=('dqn','ppo')


def weight_file(method,seed,epoch):
    return OUT/'models'/f'{method}_{seed}_r{epoch}.pt'


@lru_cache(maxsize=32)
def load_net(method,seed,epoch):
    transfer=method.startswith('old_')
    name=method.removeprefix('old_')
    path=(OLD/f'{name}_12_{seed}.pt') if transfer else weight_file(method,seed,epoch)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=model(name,12,transfer)
    net.load_state_dict(ck['model']);net.eval()
    return net


def collect(job):
    row,flow,team,method,seed,round_id,j,weights=job
    torch.set_num_threads(1)
    net=model(method,12)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    net.eval()
    batches=[]; records=[]; frames=0
    while frames<FRAME_BUDGET:
        result,batch,_=episode(row,flow,team,method,12,net,seed+round_id*10000+j*100+len(records),
                          training=True,max_steps=FRAME_BUDGET-frames,epsilon=.55-.45*(round_id-1)/(ROUNDS-1))
        frames+=result['steps']
        records.append(dict(result,seed=seed,round=round_id))
        if len(batch):
            batches.append(batch)
    return method,seed,batches,records


def eval_job(job):
    row,flow,team,m,seed,epoch,abl,save=job
    torch.set_num_threads(1)
    net=load_net(m,seed,epoch) if m not in ('rule','mpc') else None
    result,_,trace=episode(row,flow,team,m,12,net,seed,ablation=abl,trace=save)
    if save:
        name=f"{row['id']}_{flow}_{team}_{m}_{seed}_{abl}.npz"
        np.savez_compressed(OUT/'traces'/name,trace=trace)
        result['trace']=name
    return dict(result,seed=seed,round=epoch)


def train(pool,rows):
    learners={}
    for m in METHODS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            net=model(m,12)
            learners[m,seed]=(net,copy.deepcopy(net),torch.optim.Adam(net.parameters(),lr=.001 if m=='dqn' else .0003),
                              [],np.random.default_rng(seed))
    with (OUT/'training.jsonl').open('x') as f:
        for rd in range(1,ROUNDS+1):
            jobs=[]
            for (m,seed),(net,*_) in learners.items():
                weights={k:v.detach().numpy() for k,v in net.state_dict().items()}
                for j in range(6):
                    row=rows[(6*(rd-1)+j)%len(rows)]
                    flow=('weak','strong','pulse')[(j+rd)%3]
                    team=('pair','single0','pair','single1')[(j+rd)%4]
                    jobs.append((row,flow,team,m,seed,rd,j,weights))
            data={k:[] for k in learners}
            for m,s,batches,logs in pool.imap_unordered(collect,jobs):
                data[m,s].append((jobs_order(logs[0]),batches))
                for r in logs:
                    line(f,r)
            for (m,s),(net,target,opt,replay,rng) in learners.items():
                batches=[b for _,bs in sorted(data[m,s],key=lambda x:x[0]) for b in bs]
                if m=='ppo':
                    ppo_update(net,opt,batches,rng,epochs=4,batch_size=64,clip=.2,entropy_weight=.01)
                else:
                    for b in batches:
                        replay.extend(b)
                    update(net,target,opt,replay,rng,120)
                if rd in (3,6):
                    torch.save(dict(model=net.state_dict(),seed=s,round=rd),weight_file(m,s,rd))
            print('trained round',rd,flush=True)


def jobs_order(r):
    return r['task'],r['flow'],r['team']


def evaluate(pool,jobs,name):
    path=OUT/(name+'.jsonl')
    def key(r):
        return (r['task'],r['flow'],r['team'],r['method'],r['seed'],r['round'],r['ablation'])
    existing={key(r):r for r in (json.loads(l) for l in path.read_text().splitlines())} if path.exists() else {}
    todo=[j for j in jobs if (j[0]['id'],*j[1:7]) not in existing]
    with path.open('a') as f:
        for r in pool.imap_unordered(eval_job,todo):
            line(f,r);existing[key(r)]=r
    assert len(existing)==len(jobs)
    print(name,len(jobs),'complete',flush=True)
    return list(existing.values())


def selection(pool,rows):
    jobs=[(r,flow,'pair',m,s,e,'none',False) for r in rows for flow in ('weak','pulse')
          for m in METHODS for s in SEEDS for e in (3,6)]
    records=evaluate(pool,jobs,'validation')
    selected={}
    for m in METHODS:
        for s in SEEDS:
            def rank(e):
                group=[r for r in records if (r['method'],r['seed'],r['round'])==(m,s,e)]
                return tuple(np.mean([r[k] for r in group])*v for k,v in
                             [('safe',1),('success',1),('conflict',-1),('time_s',-1),('wall_s',-1)])
            selected[m,s]=max((3,6),key=rank)
    (OUT/'selected.json').write_text(json.dumps({f'{m}_{s}':v for (m,s),v in selected.items()},indent=2))
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['train','eval','classical','all'],default='all')
    parser.add_argument('--workers',type=int,default=14)
    args=parser.parse_args()
    torch.set_num_threads(1)
    panel=json.loads((OUT/'panel.json').read_text())
    (OUT/'models').mkdir(exist_ok=True)
    (OUT/'traces').mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        if args.stage in ('all','train'):
            train(pool,panel['train'])
        if args.stage=='train':
            return
        teams=('single0','single1','pair')
        classic=[(r,f,t,m,0,0,'none',True) for r in panel['test'] for f in PROFILES for t in teams for m in ('rule','mpc')]
        if args.stage in ('all','classical','eval'):
            evaluate(pool,classic,'classical')
        if args.stage=='classical':
            return
        chosen=selection(pool,panel['validation'])
        jobs=[(r,f,t,m,s,e,'none',True) for r in panel['test'] for f in PROFILES for t in teams for (m,s),e in chosen.items()]
        evaluate(pool,jobs,'test')
        # Frozen interventions on the previously unseen step profile, including unchanged controls in test.jsonl.
        more=[(r,'jump',t,m,s,e,abl,False) for r in panel['test'] for t in teams for (m,s),e in chosen.items()
              for abl in (('no_command','no_peer','eight') if t=='pair' else ('no_command',))]
        more.extend((r,'jump','pair','rule',0,0,'average',False) for r in panel['test'])
        transfer=[(r,'jump',t,'old_'+m,s,0,'none',False) for r in panel['test'] for t in teams[:2]
                  for m in METHODS for s in (41,73)]
        evaluate(pool,more,'ablations')
        evaluate(pool,transfer,'transfer')


if __name__=='__main__':
    main()
