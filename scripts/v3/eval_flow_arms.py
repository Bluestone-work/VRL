"""Evaluate flow-observation DQN arms on one held-out panel."""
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
from scripts.v3 import long_single_navigation as nav
from scripts.v3.train_flow_arms import OUT,MODES,STOPS
from scripts.v3.train_dqn_10000 import OUT as ROOT

PANEL=ROOT/'confirm_panel.json'
BASELINE=ROOT/'confirm_10000.jsonl'


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


@lru_cache(maxsize=20)
def weights(arm,stop):
    path=OUT/arm/'dqn'/f'at_{stop}.pt'
    return {k:v.numpy() for k,v in torch.load(path,weights_only=True) .items()}


def run(job):
    arm,stop,index=job
    if arm=='baseline':
        w={k:v.numpy() for k,v in torch.load(ROOT/'dqn'/'at_10000.pt',weights_only=True).items()}
        flow_mode=None
    else:
        w=weights(arm,stop)
        flow_mode=arm
    return nav.rollout(('dqn',w,index,False,0.,None,'test',flow_mode))[0]


def metrics(rows,arm,stop):
    valid=sum(r.get('flow_valid',0) for r in rows)
    decisions=sum(r.get('flow_decisions',0) for r in rows)
    mse=sum(r.get('flow_squared_error',0.) for r in rows)
    energy=sum(r.get('flow_truth_energy',0.) for r in rows)
    angle=sum(r.get('flow_cosine_sum',0.) for r in rows)
    angle_n=sum(r.get('flow_angle_samples',0) for r in rows)
    return dict(arm=arm,checkpoint=stop,n=len(rows),safe=sum(r['safe'] for r in rows),
      collision=sum(r['ending']=='collision' for r in rows),timeout=sum(r['ending']=='timeout' for r in rows),
      lost=sum(r['ending']=='lost' for r in rows),mean_time=float(np.mean([r['time_s'] for r in rows])),
      flow_decisions=decisions,flow_valid=valid,flow_valid_fraction=valid/max(decisions,1),
      flow_rmse=float(np.sqrt(mse/max(valid*3,1))),flow_cosine=float(angle/max(angle_n,1)),
      flow_truth_samples=angle_n,flow_truth_energy=energy)


def main(workers):
    panel=json.loads(PANEL.read_text())
    assert len(panel)==192 and len({r['scene_seed'] for r in panel})==192
    all_results=[]
    specs=[('baseline',10000)]
    for arm in MODES:
        for stop in STOPS:
            specs.append((arm,stop))
    with get_context('fork').Pool(workers) as pool:
        for arm,stop in specs:
            if arm!='baseline':
                path=OUT/arm/f'done_{stop}.jsonl'
            else:
                path=OUT/'baseline_done.jsonl'
            while arm!='baseline' and not (OUT/arm/'dqn'/f'at_{stop}.pt').exists():
                for name in MODES:
                    text=(OUT/name/'training.log').read_text()
                    if 'Traceback' in text:
                        raise RuntimeError(name+' training failed\n'+text[-1500:])
                time.sleep(4)
            if not path.exists():
                rows=pool.map(run,[(arm,stop,int(x['index'])) for x in panel],chunksize=2)
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rows=read(path)
            assert len(rows)==192
            for row,ref in zip(rows,panel):
                assert all(str(row[k])==str(ref[k]) for k in ('index','scene_seed','anatomy','start','target','flow'))
            all_results.append(metrics(rows,arm,stop))
            print(all_results[-1],flush=True)
            (OUT/'metrics.json').write_text(json.dumps(all_results,indent=2))
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(all_results[0]))
        w.writeheader();w.writerows(all_results)
    (OUT/'results.json').write_text(json.dumps(all_results,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    main(16)
