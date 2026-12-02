"""Run from the repository root using the navrl environment. Persists paired results per route."""
import csv
import json
import os
import sys
from pathlib import Path
from multiprocessing import get_context

import torch
sys.path.insert(0,str(Path.cwd()))
from scripts.v3 import overnight_intervention_dqn as exp

OUT=Path(__file__).resolve().parent
ARMS=('rule','optical','risk_aware')
GUIDANCE=('target','waypoints')
MODELS=json.loads((exp.OUT/'selection.json').read_text())


def run(job):
    case,arm=job
    weight='' if arm=='rule' else str(exp.OUT/f'{arm}_{MODELS[arm]}.pt')
    pair=[]
    for guide in GUIDANCE:
        row,_=exp.rollout((arm,case['index'],'test',weight,0.,0),
                          active_speed_mm_s=1.5,image_guidance=guide)
        assert all(row[k]==v for k,v in case.items())
        pair.append(dict(method=arm,guidance=guide,**row))
    return pair


def main():
    torch.set_num_threads(1)
    panel=json.loads((exp.OUT/'panels.json').read_text())['confirm']
    assert len(panel)==len({r['index'] for r in panel})==768
    # First run the original geometric baseline on every route, then the selected frozen DQNs.
    pending=OUT/'progress.jsonl'
    rows={}
    if pending.exists():
        for line in pending.read_text().splitlines():
            pair=json.loads(line)
            rows[pair[0]['index'],pair[0]['method']]=pair
    jobs=[(r,arm) for arm in ARMS for r in panel if (r['index'],arm) not in rows]
    with get_context('fork').Pool(int(os.getenv('REPLAY_WORKERS','18'))) as pool, pending.open('a') as f:
        for pair in pool.imap_unordered(run,jobs,chunksize=1):
            key=pair[0]['index'],pair[0]['method']
            rows[key]=pair
            f.write(json.dumps(pair)+'\n')
            f.flush()
            if len(rows)%64==0:
                print(f'{len(rows)} / 2304 route-method pairs',flush=True)
    all_rows=[]
    summary=[]
    for arm in ARMS:
        pairs=[rows[r['index'],arm] for r in panel]
        for case,pair in zip(panel,pairs):
            assert [r['guidance'] for r in pair]==list(GUIDANCE)
            assert all(r['method']==arm and all(r[k]==v for k,v in case.items()) for r in pair)
            all_rows.extend(pair)
        base,guide=zip(*pairs)
        for tag,group in zip(GUIDANCE,[base,guide]):
            score=exp.scores(arm,MODELS.get(arm,0),base,group)
            summary.append(dict(guidance=tag,**score))
    exp.table(OUT/'paired_routes.csv',all_rows)
    exp.table(OUT/'summary.csv',summary)
    pending.unlink()


if __name__=='__main__':
    main()
