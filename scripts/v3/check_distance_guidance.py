"""Compare straight-line and vessel-distance step changes on the two archived illustrative trajectories."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.audit_local_decisions import inputs
from scripts.v3.train_junction_guidance import DEST, scene_graph, episode
from scripts.v3.evaluate_simultaneous_release import frozen


def audit(row,record):
    scene,graph=scene_graph(json.dumps(row['task'],sort_keys=True))
    index=[0,0]
    memo={}
    cols=[]
    def measure(env,i,k):
        xyz=env.positions_mm[i]
        a,b=env.transport.ends[env.edges[i]]
        u=env.transport.coordinates(env.positions_mm[i:i+1],env.edges[i:i+1],env.solution)[3][0]
        length=env.transport.length[env.edges[i]]
        return np.array([np.linalg.norm(xyz-scene.geometry[k]),
                         min(graph.dist[a,k]+u*length,graph.dist[b,k]+(1-u)*length)])
    def select(t,i,h,a,key):
        index[i]=key
    def before(t,ep,est,requests,cmd,done):
        memo.clear()
        for i in range(2):
            if not done[i]:
                key=row['keys'][i][1:][index[i]]
                for target,k in (('next_key',key),('final_target',row['targets'][i])):
                    memo[i,target]=k,measure(ep.env,i,k)
    def after(env,wall,conflict):
        for (i,target),(k,old) in memo.items():
            if env.active[i]:
                e,g=measure(env,i,k)-old
                cols.append((target,e,g))
    m,seed=record['method'],record['seed']
    out,_,trace=episode(row,record['flow'],'pair',m,12,frozen(m,seed,record['round']),seed,trace=True,
                        on_decision=select,on_command=before,on_step=after)
    assert all(record[k]==v for k,v in out.items())
    for target in ('next_key','final_target'):
        selected=[(e,g) for key,e,g in cols if key==target]
        yield dict(method=m,task=row['id'],metric=target,active_navigating_steps=len(selected),
                   euclidean_closer=sum(e<-.001 for e,g in selected),
                   closer_but_graph_farther=sum(e<-.001 and g>.001 for e,g in selected))


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=[r for row,rec in inputs() if rec.get('trace') for r in audit(row,rec)]
    with (DEST/'distance_audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
