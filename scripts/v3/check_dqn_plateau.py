"""Continue the original full-state DQN for 400 episodes and audit held-out success."""
import argparse
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import long_single_navigation as nav

BASE=nav.OUT
OUT=BASE/'dqn_plateau'
STAGES=(192,1600,2000,2192,2400)
NAMES={192:'early',1600:'before_special',2000:'final'}


def resume(workers):
    local=OUT/'dqn'
    local.mkdir(parents=True,exist_ok=True)
    if not (local/'resume.pt').exists():
        shutil.copy2(BASE/'dqn/episodes.jsonl',local/'episodes.jsonl')
        shutil.copy2(BASE/'dqn/resume.pt',local/'resume.pt')
    nav.OUT=OUT
    for stop in STAGES[-2:]:
        saved=local/f'at_{stop}.pt'
        if saved.exists():
            continue
        nav.BUDGET['dqn']=stop
        nav.train('dqn',workers)
        shutil.copy2(local/'final.pt',saved)


def freeze_panel():
    with (BASE/'test_manifest.csv').open() as f:
        excluded={(r['anatomy'],int(r['start']),int(r['target'])) for r in csv.DictReader(f)}
    panel=[]
    for index in range(192,2000):
        row,team,flow=nav.random_route(index,'test')
        i=int(team[-1])
        key=(row['task']['anatomy'],row['starts'][i],row['targets'][i])
        if key in excluded:
            continue
        excluded.add(key)
        panel.append(dict(index=index,scene_seed=row['task']['seed'],anatomy=key[0],start=key[1],target=key[2],flow=flow))
        if len(panel)==192:
            break
    assert len(panel)==len({r['scene_seed'] for r in panel})==192
    (OUT/'additional_panel.json').write_text(json.dumps(panel))


@lru_cache(maxsize=5)
def get_weights(stage):
    path=BASE/'dqn'/(NAMES[stage]+'.pt') if stage in NAMES else OUT/'dqn'/f'at_{stage}.pt'
    return {k:v.numpy() for k,v in torch.load(path,weights_only=True).items()}


def run_test(job):
    stage,index=job
    return nav.rollout(('dqn',get_weights(stage),index,False,0.,None,'test'))[0]


def evaluate(workers,followup):
    if not (OUT/'additional_panel.json').exists():
        freeze_panel()
    new=[r['index'] for r in json.loads((OUT/'additional_panel.json').read_text())]
    with get_context('fork').Pool(workers) as pool:
        for stage in (STAGES[-2:] if followup else STAGES[:3]):
            panel=list(range(192))+new if followup else new
            records=pool.map(run_test,[(stage,i) for i in panel],chunksize=1)
            assert [r['index'] for r in records]==panel
            (OUT/f'test_{stage}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',choices=['resume','original','followup'])
    p.add_argument('--workers',type=int,default=14)
    args=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if args.job=='resume':
        resume(args.workers)
    else:
        evaluate(args.workers,args.job=='followup')
