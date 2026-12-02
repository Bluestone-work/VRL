"""Five-budget centreline DQN and validation-selected checkpoints on the frozen paired panel."""
import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.compare_waypoint_rewards import IDS, SEEDS, RANK, line, state, worker
from scripts.v3.run_waypoint_pilot import WaypointQ, update

SHORT = ROOT / 'research/NMI_V3/CENTERLINE_REWARDS12'
LONG = ROOT / 'research/NMI_V3/LONG_DQN12'
CHECKPOINTS = (10, 20)


def schedule(dev):
    rng = np.random.default_rng(20261201)
    # Keep the short run's first pass. Preserve the 4+4 composition of each later batch.
    order = list(dev)
    for _ in range(4):
        ordinary = [r for r in dev if r['suite'] == 'ordinary']
        crossed = [r for r in dev if r['suite'] == 'crossing']
        for a, b in zip(rng.permutation(len(ordinary)), rng.permutation(len(crossed))):
            order.extend((ordinary[a], crossed[b]))
    return order


def score(rows):
    return tuple(float(np.mean([r[k.lstrip('-')] for r in rows])) * (-1 if k.startswith('-') else 1) for k in RANK)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=LONG)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    splits = json.loads((SHORT/'scenarios.json').read_text())
    order = schedule(splits['dev'])
    eps = [.4,.3,.2,.1] + np.linspace(.15, .03, 16).tolist()
    (args.out/'protocol.json').write_text(json.dumps(dict(seeds=SEEDS, action_ids=IDS,
        reward='combined', episodes_per_round=8, updates_per_round=240, rounds=20,
        epsilon=eps, buffer='all accumulated transitions', checkpoints=CHECKPOINTS,
        selection='per seed, validation only, earliest on ties', rank=RANK,
        data_source=str(SHORT/'scenarios.json'), training_order=[r['base_task_hash'] for r in order]), indent=2))
    torch.set_num_threads(1)
    models={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=WaypointQ(centerline=True,action_ids=IDS)
        models[seed]=(net,copy.deepcopy(net),torch.optim.Adam(net.parameters(),lr=.001),[],np.random.default_rng(seed))
    with mp.get_context('fork').Pool(args.workers) as pool, (args.out/'training.jsonl').open('x') as log:
        for epoch,epsilon in enumerate(eps):
            weights={s:state(m[0]) for s,m in models.items()}
            jobs=[(r,'combined',s+8*epoch+j,epsilon,weights[s],True)
                  for j,r in enumerate(order[8*epoch:8*(epoch+1)]) for s in SEEDS]
            for i,(r,tr) in enumerate(pool.imap(worker,jobs)):
                s=SEEDS[i%len(SEEDS)]
                models[s][3].extend(tr)
                line(log,dict(r,seed=s,epoch=epoch+1,transitions=len(tr)))
            for s,(net,target,opt,replay,rng) in models.items():
                update(net,target,opt,replay,rng,240)
                if epoch+1==4:
                    old=torch.load(SHORT/f'combined_{s}.pt',map_location='cpu',weights_only=True)
                    if not all(torch.equal(v,old['state_dict'][k]) for k,v in net.state_dict().items()):
                        raise ValueError('short training prefix diverged')
                if epoch+1 in CHECKPOINTS:
                    torch.save(dict(action_ids=IDS,reward_design='combined',seed=s,epoch=epoch+1,
                                    state_dict=net.state_dict()),args.out/f'dqn_{s}_r{epoch+1}.pt')
            print(f'round {epoch+1}/20',flush=True)
        frozen={(s,e):{k:v.numpy() for k,v in torch.load(args.out/f'dqn_{s}_r{e}.pt',
            map_location='cpu',weights_only=True)['state_dict'].items()} for s in SEEDS for e in CHECKPOINTS}
        entries=list(frozen)
        for split in ('validation','test'):
            jobs=[(r,'combined',s,0.,frozen[s,e],False) for r in splits[split] for s,e in entries]
            results=[]
            with (args.out/f'{split}.jsonl').open('x') as log_eval:
                for i,(r,_) in enumerate(pool.imap(worker,jobs)):
                    s,e=entries[i%len(entries)]
                    row=dict(r,method='dqn',seed=s,epoch=e)
                    line(log_eval,row)
                    results.append(row)
            if split=='validation':
                selected={s:max(CHECKPOINTS,key=lambda e:score([r for r in results if r['seed']==s and r['epoch']==e])) for s in SEEDS}
                (args.out/'selected.json').write_text(json.dumps(selected))
            print(split,'complete',flush=True)


if __name__=='__main__':
    main()
