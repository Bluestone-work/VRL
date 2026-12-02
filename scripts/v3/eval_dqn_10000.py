"""Pair monitored checkpoints on the old panels and confirm them on untouched routes."""
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.train_dqn_10000 import BASE,PLATEAU,OUT,CHECKPOINTS,nav


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def get_panels():
    with (BASE/'test_manifest.csv').open() as f:
        old=list(csv.DictReader(f))
    second=json.loads((PLATEAU/'additional_panel.json').read_text())
    path=OUT/'confirm_panel.json'
    if not path.exists():
        used={(r['anatomy'],int(r['start']),int(r['target'])) for r in old+second}
        new=[]
        for j in range(20000,24000):
            row,team,flow=nav.random_route(j,'test')
            i=int(team[-1])
            pair=(row['task']['anatomy'],row['starts'][i],row['targets'][i])
            if pair in used:
                continue
            used.add(pair)
            new.append(dict(index=j,scene_seed=row['task']['seed'],anatomy=pair[0],start=pair[1],
                            target=pair[2],flow=flow))
            if len(new)==192:
                break
        assert len(new)==192
        path.write_text(json.dumps(new,indent=1))
    new=json.loads(path.read_text())
    allrows=old+second+new
    assert len({r['anatomy']+f"/{r['start']}/{r['target']}" for r in allrows})==576
    assert len({int(r['scene_seed']) for r in allrows})==576
    return old,second,new


def ckpt(n):
    if n==2400:
        return PLATEAU/'dqn/at_2400.pt'
    return OUT/'dqn'/f'at_{n}.pt'


@lru_cache(maxsize=3)
def load_weights(n):
    return {k:v.numpy() for k,v in torch.load(ckpt(n),weights_only=True).items()}


def rollout(job):
    n,i=job
    method='rule' if n=='rule' else 'dqn'
    snapshot=None if n=='rule' else load_weights(n)
    return nav.rollout((method,snapshot,i,False,0.,None,'test'))[0]


def eval_checkpoint(n,panel,label,workers):
    path=OUT/f'{label}_{n}.jsonl'
    if n==2400 and label=='monitor':
        path=PLATEAU/'test_2400.jsonl'
    if not path.exists():
        jobs=[(n,int(r['index'])) for r in panel]
        with get_context('fork').Pool(workers) as pool:
            rows=pool.map(rollout,jobs,chunksize=2)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        tmp.replace(path)
    rows=read(path)
    assert len(rows)==len(panel)
    for r,ref in zip(rows,panel):
        assert all(str(r[k])==str(ref[k]) for k in ['index','anatomy','start','target','scene_seed','flow'])
        assert r['safe']==(r['ending']=='success')
    return rows


def metrics(n,label,rows):
    return dict(checkpoint=n,panel=label,n=len(rows),safe=sum(r['safe'] for r in rows),
        collision=sum(r['ending']=='collision' for r in rows),timeout=sum(r['ending']=='timeout' for r in rows),
        lost=sum(r['ending']=='lost' for r in rows),mean_scored_s=np.mean([r['time_s'] for r in rows]))


def main():
    old,second,new=get_panels()
    scoring=old+second
    tracked=[]
    for n in CHECKPOINTS:
        while not ckpt(n).exists():
            log=(OUT/'training.log').read_text()
            if 'Traceback' in log:
                raise RuntimeError(log[-900:])
            time.sleep(3)
        rows=eval_checkpoint(n,scoring,'monitor',8 if n<10000 else 18)
        tracked.extend([metrics(n,'original',rows[:192]),metrics(n,'additional',rows[192:]),metrics(n,'combined',rows)])
        write_csv(OUT/'monitor.csv',tracked)
        print('evaluated',tracked[-1],flush=True)
    candidates=[r for r in tracked if r['panel']=='combined']
    winner=max(candidates,key=lambda r:(r['safe'],-r['collision'],-r['mean_scored_s'],-r['checkpoint']))['checkpoint']
    (OUT/'selection.json').write_text(json.dumps(dict(checkpoint=winner,monitored=CHECKPOINTS,
        ranking=['more safe arrivals','fewer collisions','lower scored time','earlier checkpoint']),indent=1))
    results=[]
    for n in dict.fromkeys([2400,10000,winner,'rule']):
        rows=eval_checkpoint(n,new,'confirm',18)
        results.append(metrics(n,'confirm',rows))
    write_csv(OUT/'confirm.csv',results)
    print('confirmation',results,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
