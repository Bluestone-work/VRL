"""Mine pre-event decision states and replay the geometrical prefix exactly."""
import argparse
import hashlib
import json
import sys
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_episode import episode, model, scene_graph
from scripts.v3.train_single_navigation import DEST as SINGLE, PROFILES, TEAMS, check_single
from scripts.v3.full_navigation_panel import BaseTask, TEST_ANATOMIES, candidates, identify, separated_row

DEST=SINGLE/'encounters'
DT=.1
HORIZON=20  # control steps after an intervention, two seconds


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def write(path,records):
    with path.open('w') as f:
        for r in records:
            f.write(json.dumps(r)+'\n')


def extra_panel(offset,names,patterns):
    rows=[]
    for i,a in enumerate(names):
        for j,pattern in enumerate(patterns):
            spec=BaseTask(a,offset+100*i+j,2,pattern,'weak',split='encounter')
            nearest,=[r for r in candidates(vars(spec)) if r['mode']=='nearest']
            nearest['id']=identify(nearest)
            row=separated_row(nearest,10.,'junction','current_preview')
            if row is None:
                raise ValueError(f'missing release pair in {spec}')
            rows.append(row)
    return rows


def prepare():
    old=json.loads((SINGLE/'panels.json').read_text())['fork_current']
    panels={'train':old['train']+extra_panel(401000,TEST_ANATOMIES[:3],('dispersed','clustered')),
            'validation':old['validation']+extra_panel(402000,TEST_ANATOMIES,('dispersed','clustered')),
            'test':extra_panel(410000,TEST_ANATOMIES,('dispersed','clustered'))}
    seen=set()
    for rows in panels.values():
        ids={r['task']['seed'] for r in rows}
        assert len(ids)==len(rows) and not ids & seen
        seen.update(ids)
    (DEST/'panel.json').write_text(json.dumps(panels))


def scenario(row,team,variant):
    if variant=='natural':
        return row
    scene,_=scene_graph(json.dumps(row['task'],sort_keys=True))
    i=TEAMS.index(team)
    line=scene.geometry[row['paths'][i]]
    lengths=np.linalg.norm(np.diff(line,axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    if arc[-1]<.8:
        return None
    # A single passive particle is repositioned along the path only at time zero.
    distance=min(2.2+.25*(row['task']['seed']%4),.55*arc[-1])
    j=min(np.searchsorted(arc,distance,side='right')-1,len(lengths)-1)
    pos=line[j]+(line[j+1]-line[j])*(distance-arc[j])/lengths[j]
    particles=scene.particles.copy()
    if np.linalg.norm(particles[1:]-pos,axis=1).min()<.05 or np.linalg.norm(scene.geometry[row['starts']]-pos,axis=1).min()<.12:
        return None
    particles[0]=pos
    return dict(row,challenge_particles_mm=particles.tolist())


@lru_cache(maxsize=1)
def prior():
    net=model('bounded_dqn',12)
    net.load_state_dict(torch.load(SINGLE/'bounded_dqn'/'fork_current_bounded_dqn_41_r0.pt',weights_only=True))
    return net.eval()


class DecisionPolicy:
    def __init__(self,start,policy=None,force=None):
        self.start=start
        self.policy=policy
        self.force=force
        self.count=0

    def __call__(self,h,mask):
        index=self.count
        self.count+=1
        if index==self.start and self.force is not None:
            logits=torch.zeros((1,12))
            logits[0,self.force]=1.
            return logits
        if index>=self.start and self.policy is not None:
            return self.policy(h,mask)
        return prior()(h,mask)


def run(row,team,flow,*,anchor=None,policy=None,force=None,stop=None,wall_trace=None,wall_view=None,on_history=None,flow_trace=None):
    index=TEAMS.index(team)
    _,graph=scene_graph(json.dumps(row['task'],sort_keys=True))
    state_hash=hashlib.sha256()
    states=[]
    timeline=[]
    anchor_history=None
    start=anchor['index'] if anchor else -1
    def decision(t,i,h,a,k):
        nonlocal anchor_history
        assert i==index
        if on_history is not None:
            on_history(round(t/DT),h,a)
        sig=state_hash.copy()
        sig.update(h.tobytes())
        sig.update(np.asarray([k],np.int64).tobytes())
        states.append((round(t/DT),sig.hexdigest(),int(a)))
        if len(states)-1==start:
            assert states[-1][:2]==(anchor['step'],anchor['digest'])
            anchor_history=h.copy()
    def command(t,ep,est,requests,cmd,done):
        state_hash.update(ep.env.positions_mm.tobytes())
        state_hash.update(ep.env.active.tobytes())
        state_hash.update(cmd.tobytes())
        if policy is not None:
            policy.control_step = round(t/DT)+1
    def physics(env,info,geo,flow_vector):
        if flow_trace is not None:
            flow_trace.append(flow_vector[index].copy())
        active=env.active[2:]
        gap=100.
        if active.any():
            distances=np.linalg.norm(env.positions_mm[2:][active]-env.positions_mm[index],axis=1)
            gap=float(np.min(distances-env.body_radius[index]-env.body_radius[2:][active]))
        edge=env.edges[index]
        a,b=env.transport.ends[edge]
        target=row['targets'][index]
        orientation=np.sign(graph.dist[a,target]-graph.dist[b,target])
        along=float(orientation*(flow_vector[index]@env.transport.direction[edge]))
        if wall_trace is not None:
            _,radius,radial,_=env.transport.coordinates(env.positions_mm[index:index+1],env.edges[index:index+1],env.solution)
            wall_trace.append(float(radius[0]-radial[0]-env.body_radius[index]))
        timeline.append((float(geo[index]),float(info['wall_contact_s'][index]),
                         int(info['particle_collision_events'][index]),gap,along,float(info['particle_contact_s'][index])))
    res,_,_=episode(row,flow,team,'bounded_dqn',12,DecisionPolicy(start,policy,force),41,
                    on_decision=decision,on_command=command,on_physics=physics,max_steps=stop,on_wall_view=wall_view)
    check_single(res)
    if anchor:
        assert anchor_history is not None, (team,flow,anchor)
    return res,states,np.asarray(timeline),anchor_history


def choose_anchor(row,team,res,states,data):
    geo,wall,events,gap,along,part=data.T
    idx=TEAMS.index(team)
    # Backslip is a cumulative loss of >=0.15 mm while the local current opposes the target.
    last=float(row['length_mm'][idx])
    best=last
    back=[]
    for t,(v,f) in enumerate(zip(geo,along)):
        if f>=-.02:
            best=v
        else:
            best=min(best,last)
            if v-best>=.15:
                back.append(t)
        last=v
    hits={'particle_contact':np.flatnonzero((events>0)|(part>0)), 'wall':np.flatnonzero(wall>0),
          'backslip':back, 'particle_near':np.flatnonzero(gap<.20)}
    # Prefer the first physical contact so the common prefix can still earn a contact-free arrival.
    contact=[(int(hits[k][0]),k) for k in ('particle_contact','wall') if len(hits[k])]
    if contact:
        event,kind=min(contact)
    elif back:
        event,kind=back[0],'backslip'
    elif len(hits['particle_near']):
        event,kind=int(hits['particle_near'][0]),'particle_near'
    elif res['safe']:
        event,kind=len(data)//2,'clean'
    else:
        event,kind=len(data)-1,'other_failure'
    cutoff=max(0,event-10)
    j=max(i for i,s in enumerate(states) if s[0]<=cutoff)
    step,digest,action=states[j]
    assert not np.any(wall[:step]) and not np.any(part[:step]) and not np.any(events[:step])
    return dict(index=j,step=step,digest=digest,baseline_action=action,event_step=event,kind=kind,
                labels=[k for k,v in hits.items() if len(v)],safe=res['safe'],success=res['success'],
                time_s=res['time_s'],wall_s=res['wall_s'],particle_events=res['particle_events'],
                start_geo=float(geo[step-1]) if step else float(row['length_mm'][idx]))


def mine(job):
    split,row,t,f,v=job
    case=scenario(row,t,v)
    if case is None:
        return None
    res,states,data,_=run(case,t,f)
    return dict(split=split,task=row['id'],team=t,flow=f,variant=v,**choose_anchor(case,t,res,states,data))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=18)
    parser.add_argument('--split',choices=('train','validation','test'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    prepare()
    panels=json.loads((DEST/'panel.json').read_text())
    with get_context('fork').Pool(args.workers) as pool:
        for split,rows in panels.items():
            if args.split and split!=args.split:
                continue
            jobs=[(split,*arg) for arg in product(rows,TEAMS,PROFILES,('natural','seeded_particle'))]
            g=[r for r in pool.imap_unordered(mine,jobs) if r]
            write(DEST/f'{split}_anchors.jsonl',sorted(g,key=lambda r:(r['task'],r['team'],r['flow'],r['variant'])))
            from collections import Counter
            print(split,len(g),Counter(r['kind'] for r in g),flush=True)
