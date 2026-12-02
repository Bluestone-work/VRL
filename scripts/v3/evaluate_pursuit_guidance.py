"""Pursuit baseline on the 768 camera test routes: the local geometric rule (wall-ray and
particle penalties, as the safety layer of marl/pursuit_controllers) chasing a pure-pursuit
carrot on the known-map centreline."""
import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp
from scripts.v3 import full_navigation_episode as fne

OUT=exp.OUT/'biplane_guidance_1p50'/'pursuit_baseline'


def run(job):
    j,look=job
    fne.PURSUIT_LOOKAHEAD_MM=look
    row,team,flow=exp.nav.random_route(j,'test')
    r,_,_=fne.episode(row,flow,team,'rule',12,None,exp.nav.SEED+j,first_contact_ends=True,
                      active_speed_mm_s=1.5,image_guidance='pursuit')
    return dict(index=j,flow=flow,lookahead_mm=look,ending=r['ending'],time_s=r['time_s'],
                wall=r['wall_s']>0,particle=r['particle_events']>0 or r['particle_s']>0)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lookahead',type=float,nargs='+',default=[.4,.7])
    ap.add_argument('--panel',choices=('validation','confirm'),default='confirm')
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    panel=json.loads((exp.OUT/'panels.json').read_text())[a.panel]
    with get_context('fork').Pool(a.workers) as pool:
        for look in a.lookahead:
            rows=pool.map(run,[(p['index'],look) for p in panel],chunksize=4)
            exp.save_json(OUT/f'{a.panel}_rule_pursuit_{look:.2f}.json',rows)
            print(a.panel,look,dict(Counter(r['ending'] for r in rows)),flush=True)
