"""Offline failure localisation for forks-only camera DQNs on the 768 test routes.

The remaining route length at termination locates the cluster on the prescribed path.
For the fork-only stage it was in, `severity` is the largest centreline deviation from
the straight chord to the stage goal divided by the waypoint planner's allowance
(the same criterion stage_guides uses to insert an intermediate waypoint)."""
import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp
from scripts.v3.full_navigation_episode import scene_graph

ROOT=exp.OUT/'biplane_guidance_1p50'


def chord_severity(g,path,a,b):
    if b-a<2:
        return 0.
    pts=g.points[path[a:b+1]];axis=pts[-1]-pts[0]
    frac=np.clip((pts[1:-1]-pts[0])@axis/max(axis@axis,1e-12),0.,1.)
    err=np.linalg.norm(pts[1:-1]-(pts[0]+frac[:,None]*axis),axis=1)
    allowance=np.clip(.35*(g.radius[path[a+1:b]]-g.body),.04,.25)
    return float((err/allowance).max())


def route(j):
    row,team,flow=exp.nav.random_route(j,'test');i=int(team[-1])
    _,g=scene_graph(json.dumps(row['task'],sort_keys=True))
    path=row['paths'][i];target=path[-1]
    fork=[k for k,n in enumerate(path[1:-1],1) if g.degree[n]>=3]
    stages=[0]+fork+[len(path)-1]
    remaining=g.dist[path,target]
    sev=[chord_severity(g,path,a,b) for a,b in zip(stages,stages[1:])]
    seglen=[float(remaining[a]-remaining[b]) for a,b in zip(stages,stages[1:])]
    wp,_=row['keys'][i],None
    return dict(index=j,flow=flow,anatomy=row['task']['anatomy'],length_mm=float(remaining[0]),forks=len(fork),
                stage_bounds=[float(remaining[k]) for k in stages],severity=sev,stage_len=seglen,
                fork_remaining=[float(remaining[k]) for k in fork],waypoints=len(wp)-1)


def locate(info,final):
    b=info['stage_bounds']
    s=next((k for k in range(len(b)-1) if b[k+1]<=final<=b[k]+1e-9),0 if final>b[0] else len(b)-2)
    near=min([abs(final-f) for f in info['fork_remaining']],default=np.inf)
    return s,near


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('results',nargs='+',help='confirm-style json files (label=path)')
    a=ap.parse_args()
    panel=[p['index'] for p in json.loads((exp.OUT/'panels.json').read_text())['confirm']]
    cache=ROOT/'stall_diagnosis'/'route_stages.json'
    if cache.exists():
        infos={r['index']:r for r in json.loads(cache.read_text())}
    else:
        with get_context('fork').Pool(8) as pool:
            infos={r['index']:r for r in pool.map(route,panel,chunksize=4)}
        exp.save_json(cache,list(infos.values()))
    out=[]
    for spec in a.results:
        label,path=spec.split('=',1)
        for r in json.loads(Path(path).read_text()):
            info=infos[r['index']];s,near=locate(info,r['final_route_mm'])
            out.append(dict(method=label,index=r['index'],flow=r['flow'],ending=r['ending'],forks=info['forks'],
                length_mm=round(info['length_mm'],2),final_route_mm=round(r['final_route_mm'],2),
                progress=round(1-r['final_route_mm']/max(info['length_mm'],1e-9),3),stage=s,stages=len(info['severity']),
                stage_severity=round(info['severity'][s],2),route_max_severity=round(max(info['severity']),2),
                stage_len_mm=round(info['stage_len'][s],2),near_fork_mm=round(near,2),waypoints=info['waypoints'],
                min_gap_mm=round(r['min_gap_mm'],3)))
    with open(ROOT/'stall_diagnosis'/'failure_locations.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(len(out),'rows')
