"""Select on the previously used routes, then evaluate all arms on fresh paired routes."""
import json
from pathlib import Path
from multiprocessing import get_context
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.eval_dqn_10000 import get_panels,write_csv
from scripts.v3.eval_flow_arms import MODES,STOPS,OUT,nav,metrics,read,run


def freeze():
    path=OUT/'new_routes.json'
    if path.exists():
        return json.loads(path.read_text())
    used={(r['anatomy'],int(r['start']),int(r['target'])) for panel in get_panels() for r in panel}
    panel=[]
    for i in range(40000,48000):
        row,team,flow=nav.random_route(i,'test')
        j=int(team[-1])
        pair=row['task']['anatomy'],row['starts'][j],row['targets'][j]
        if pair in used:
            continue
        used.add(pair)
        panel.append(dict(index=i,anatomy=pair[0],start=pair[1],target=pair[2],scene_seed=row['task']['seed'],flow=flow))
        if len(panel)==192:
            break
    assert len(panel)==len({r['scene_seed'] for r in panel})==192
    path.write_text(json.dumps(panel,indent=1))
    return panel


def evaluate(job):
    arm,k,i=job
    if arm=='rule':
        return nav.rollout(('rule',None,i,False,0.,None,'test'))[0]
    return run(job)


def main():
    panel=freeze()
    while not (OUT/'results.json').exists():
        for path in [OUT/'evaluation.log',*(OUT/a/'training.log' for a in MODES)]:
            if 'Traceback' in path.read_text():
                raise RuntimeError(path.read_text()[-800:])
        time.sleep(3)
    monitor=json.loads((OUT/'results.json').read_text())
    chosen={}
    for arm in MODES:
        candidates=[r for r in monitor if r['arm']==arm]
        assert sorted(r['checkpoint'] for r in candidates)==list(STOPS)
        winner=max(candidates,key=lambda r:(r['safe'],-r['collision'],-r['mean_time'],-r['checkpoint']))
        chosen[arm]=winner['checkpoint']
    (OUT/'selected.json').write_text(json.dumps(chosen,indent=2))
    specs=[('baseline',10000),('rule',0)]
    specs.extend((arm,step) for arm in MODES for step in dict.fromkeys((chosen[arm],STOPS[-1])))
    summary=[]; splits=[]
    with get_context('fork').Pool(20) as pool:
        for arm,k in specs:
            path=OUT/f'confirm_{arm}_{k}.jsonl'
            if not path.exists():
                rows=pool.map(evaluate,[(arm,k,r['index']) for r in panel],chunksize=1)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                tmp.replace(path)
            rows=read(path)
            assert len(rows)==192
            for r,p in zip(rows,panel):
                assert all(r[f]==p[f] for f in p)
            summary.append(metrics(rows,arm,k))
            for flow in sorted({r['flow'] for r in rows}):
                splits.append(dict(flow=flow,**metrics([r for r in rows if r['flow']==flow],arm,k)))
            print('confirmed',arm,k,summary[-1]['safe'],flush=True)
    write_csv(OUT/'confirmation.csv',summary)
    write_csv(OUT/'by_flow.csv',splits)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
