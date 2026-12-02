"""Run the pursuit rule on extra training routes and record its endings, for failure-focused RL training."""
import argparse
from collections import Counter
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp

OUT=exp.OUT/'biplane_guidance_1p50'/'pursuit_baseline'
run=partial(exp.rollout,active_speed_mm_s=1.5,image_guidance='pursuit')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--start',type=int,default=420000)
    ap.add_argument('--count',type=int,default=3000)
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    with get_context('fork').Pool(a.workers) as pool:
        rows=[r for r,_ in pool.imap(run,[('rule',j,'train','',0.,0) for j in range(a.start,a.start+a.count)],chunksize=4)]
    exp.save_json(OUT/f'train_rule_pursuit_{a.start}_{a.count}.json',rows)
    print(Counter(r['ending'] for r in rows))
