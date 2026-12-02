"""Preoperative fork stages and curved-segment guides for the full-route visual pilot."""
import numpy as np


def stage_guides(graph, path):
    # A structural stage ends at a junction or final target. Include the first
    # downstream waypoint on the prescribed outgoing limb, including fork launches.
    last = len(path)-1
    mandatory = {0,last}
    exits = []
    for k,node in enumerate(path[:-1]):
        if graph.degree[node] < 3:
            continue
        mandatory.add(k)
        j = k+1
        while j<last and graph.dist[node,path[j]]<1.0 and graph.degree[path[j]]<3:
            j+=1
        mandatory.add(j)
        if j<last and graph.degree[path[j]]<3:
            exits.append(path[j])
    keep = set(mandatory)
    def split(a,b):
        if b-a<2:
            return
        points=graph.points[path[a:b+1]]
        axis=points[-1]-points[0]
        frac=np.clip((points[1:-1]-points[0])@axis/max(axis@axis,1e-12),0.,1.)
        err=np.linalg.norm(points[1:-1]-(points[0]+frac[:,None]*axis),axis=1)
        allowance=np.clip(.35*(graph.radius[path[a+1:b]]-graph.body),.04,.25)
        severity=err/allowance
        if severity.max()>1.:
            k=a+1+int(severity.argmax())
            keep.add(k)
            split(a,k);split(k,b)
    ordered=sorted(mandatory)
    for a,b in zip(ordered,ordered[1:]):
        split(a,b)
    return [path[k] for k in sorted(keep)],list(dict.fromkeys(exits))


def smooth_cost(old, new, previous_key, key, obs, progress):
    # Permit changes on a new guide, stalled execution, uncertain tracks or visible hazards.
    if old is None or previous_key!=key or progress<=.02 or not obs[9:12].all():
        return 0.
    slots=obs[21:56].reshape(-1,7)
    if (obs[13:21].min()<.35 or np.any(slots[:,0]) or
            (obs[56] and np.linalg.norm(obs[57:60])<3.)):
        return 0.
    a,b=np.linalg.norm(old),np.linalg.norm(new)
    if min(a,b)<1e-6:
        return .08 if max(a,b)>.1 else 0.
    return .12*max(0.,.5-float(np.clip(old@new/(a*b),-1,1)))
