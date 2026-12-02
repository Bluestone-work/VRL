"""Diagnostic only: at the decision where a centre DQN starts a long hold, are any of the
11 moving candidates geometrically inside the lumen?  Uses simulator geometry (not policy input)."""
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp
from scripts.v3.diagnose_center_stall import ROOT, OUT
from marl.v3 import center_camera_dqn as centered


def clearance(env,points):
    """Union-of-tubes surface clearance (mm) for the leading body; >0 means inside the lumen."""
    t=env.transport
    r=np.asarray(env.solution['radius_mm'])[t.ends]
    flat=points.reshape(-1,3)
    u=np.clip(((flat[:,None]-t.a)*t.ab).sum(-1)/t.length**2,0,1)
    d=np.linalg.norm(t.a+u[...,None]*t.ab-flat[:,None],axis=-1)
    lumen=r[:,0]*(1-u)+r[:,1]*u
    return (lumen-d).max(1).reshape(points.shape[:-1])-env.body_radius[0]


def run(job):
    arm,ck,j,want_hold=job
    net=exp.load_net(arm,str(ROOT/f'forks_dqn_{arm}'/f'{arm}_forks_{ck}.pt'))
    row,team,flow=exp.nav.random_route(j,'test')
    state=dict(env=None,cand=None,run=0,done=None,n=0)
    def on_physics(env,*_):state['env']=env
    def on_candidates(i,moves,goal,pos):state['cand']=(moves.copy(),goal.copy(),pos.copy())
    def on_decision(now,i,h,a,k):
        state['n']+=1
        state['run']=state['run']+1 if a==11 else 0
        if state['done'] is None and state['env'] is not None and (
            (want_hold and state['run']==3) or (not want_hold and state['n']==2)):
            moves,goal,pos=state['cand']
            s=np.linspace(0,1,9)[1:]
            pts=pos+s[None,:,None]*moves[:,None,:]
            gap=clearance(state['env'],pts).min(axis=1)
            state['done']=dict(t=now,stage=k,gap_now=float(clearance(state['env'],pos[None])[0]),
                               goal_mm=float(np.linalg.norm(goal-pos)),move_gaps=gap.round(3).tolist())
    exp.nav.episode(row,flow,team,'dqn',12,net,exp.nav.SEED+j,first_contact_ends=True,active_speed_mm_s=1.5,
        image_guidance='forks',center_camera=centered.CameraInputs(arm),on_physics=on_physics,
        on_candidates=on_candidates,on_decision=on_decision)
    return dict(index=j,flow=flow,kind='stall' if want_hold else 'success',**(state['done'] or {}))


if __name__=='__main__':
    torch.set_num_threads(1)
    arm='center_base';ck=9000
    rows=json.loads((ROOT/f'forks_dqn_{arm}'/'confirm.json').read_text())
    jobs=[(arm,ck,r['index'],True) for r in rows if r['ending']=='timeout' and r['action_counts'][11]>=3]
    jobs+=[(arm,ck,r['index'],False) for r in rows if r['ending']=='success'][:150]
    with get_context('fork').Pool(6) as pool:
        out=pool.map(run,jobs,chunksize=1)
    exp.save_json(OUT/'stall_candidate_geometry.json',out)
    for kind in ('stall','success'):
        rr=[r for r in out if r['kind']==kind and 'move_gaps' in r]
        g=np.array([r['move_gaps'] for r in rr])  # 12 candidates, index 11 is hold (zero move)
        moving=g[:,:11]
        print(kind,len(rr),'gap_now median %.3f'%np.median([r['gap_now'] for r in rr]),
              'forward(0) inside: %.2f'%(moving[:,0]>0).mean(),
              'any moving candidate inside: %.2f'%(moving>0).any(1).mean(),
              'mean #inside of 11: %.2f'%(moving>0).sum(1).mean(),
              'goal dist median %.1f mm'%np.median([r['goal_mm'] for r in rr]))
