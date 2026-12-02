"""Evaluate the pursuit rule or a (mean-Q ensemble of) rule-prior DQN under harsher blood-flow / particle conditions."""
import argparse
from collections import Counter
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_q_ensemble as ens
from scripts.v3 import full_navigation_episode as fe

exp=ens.exp
STRESS={}


def harsher(*args,**kw):
    kw['flow_inlet_mm_s']*=STRESS['flow']
    return harsher.base(*args,**kw)


harsher.base=fe.LysisEpisode
fe.LysisEpisode=harsher


def wider(delta,normal,size):
    # Same action layout with the ring offset scaled; used to test whether steering range limits sparse guidance.
    from marl.v3 import local_camera as lc
    refs,n=wider.base(delta,normal,size)
    length=np.linalg.norm(delta)
    advance=min(lc.STRIDE,length)*delta/max(length,1.e-8)
    ids=list(lc.ACTION_SETS[size])
    for row,k in enumerate(ids):
        if 4<=k<len(lc.RING)+4:
            refs[row]=advance+(refs[row]-advance)*STRESS['ring']/.35
    return refs,n


wider.base=fe.references
fe.references=wider


def shifted(points,mm,taper=1.):
    """Roadmap registration error: a rigid shift of the planned centreline, tapered to zero at the
    known start and at the target (annotated in the live images); direction fixed per route."""
    points=np.asarray(points,float)
    if mm<=0 or len(points)<2:
        return points
    cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    rng=np.random.default_rng(int.from_bytes(np.round(points[[0,-1]],3).tobytes()[:8],'little')%(2**32))
    e=rng.normal(size=3);e/=np.linalg.norm(e)
    if STRESS.get('map_random'):
        mm*=rng.uniform()
    w=np.clip(np.minimum(cum,cum[-1]-cum)/taper,0.,1.)
    return points+mm*w[:,None]*e


class MisregisteredCarrot(fe.Carrot):
    def __init__(self,points):
        super().__init__(shifted(points,STRESS.get('map_mm',0.)))


fe.Carrot=MisregisteredCarrot


def continuing(*args,**kw):
    # Sliding wall contact is recorded and costed but no longer ends the episode; particle contact still does.
    fe.WALL_CONTACT_ENDS=not STRESS.get('contact_ok')
    return continuing.base(*args,**kw)


continuing.base=exp.nav.episode
exp.nav.episode=continuing


def crowded(*args,**kw):
    # Registered scenes with more flow-advected particles (a new base task, so a new scene per route).
    if STRESS.get('particles') is not None:
        kw['obstacles']=STRESS['particles']
    return crowded.base(*args,**kw)


crowded.base=exp.nav.BaseTask
exp.nav.BaseTask=crowded


def tuned_rule(obs,moves):
    # The pursuit rule with a retuned particle-avoidance weight and clearance (defaults 4 and .32 mm).
    from marl.v3 import local_camera as lc
    weight,gap0=STRESS['avoid']
    scores=-np.linalg.norm(obs[:3]-moves,axis=1)
    for visible,*values in obs[21:].reshape(lc.SLOTS,7):
        if not visible:
            continue
        offset,relv=np.split(np.asarray(values),2)
        delta=moves-.5*(obs[3:6]+relv)
        fraction=np.clip((delta@offset)/np.maximum((delta**2).sum(1),1.e-9),0.,1.)
        gap=np.linalg.norm(offset-fraction[:,None]*delta,axis=1)
        scores-=weight*np.maximum(gap0-gap,0.)
    for view,axes in enumerate(lc.VIEW_AXES):
        projections=moves[:,axes]@lc.RAYS.T
        scores-=2.*np.maximum(projections+.10-obs[13+4*view:17+4*view],0.).max(axis=1)
    return scores


def misregistered(run,job):
    STRESS['map_random']=job[2]=='train'
    return run(job)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label')
    ap.add_argument('members',nargs='*',help='arm=weights.pt; omit for the pursuit rule')
    ap.add_argument('--panel',choices=('validation','confirm'),default='validation')
    ap.add_argument('--flow',type=float,default=1.)
    ap.add_argument('--particles',type=int)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--ring',type=float,default=.35)
    ap.add_argument('--map-mm',type=float,default=0.)
    ap.add_argument('--contact-ok',action='store_true')
    ap.add_argument('--pulse',type=float,default=1.,help='Scale of the pulsatile profile mean inflow.')
    ap.add_argument('--guidance',choices=('pursuit','forks'),default='pursuit')
    ap.add_argument('--avoid',type=float,nargs=2,metavar=('WEIGHT','GAP'),help='Retuned rule particle avoidance.')
    a=ap.parse_args()
    if a.avoid:
        from marl.v3 import local_camera as lc
        STRESS['avoid']=a.avoid;lc.rule_scores=tuned_rule
    if a.pulse!=1.:
        inlet,pulse,jump=fe.PROFILES['pulse'];fe.PROFILES['pulse']=(inlet*a.pulse,pulse,jump)
    STRESS.update(flow=a.flow,particles=a.particles,ring=a.ring,map_mm=a.map_mm,contact_ok=a.contact_ok)
    torch.set_num_threads(1)
    if a.members:
        arm,spec=a.members[0].split('=')[0],','.join(a.members)
    else:
        arm,spec='rule',''
    panel=json.loads((exp.OUT/'panels.json').read_text())[a.panel]
    run=partial(exp.rollout,active_speed_mm_s=1.5,image_guidance=a.guidance)
    with get_context('fork').Pool(a.workers) as pool:
        rows=[r for r,_ in pool.imap(run,[(arm,p['index'],'test',spec,0.,0) for p in panel],chunksize=2)]
    tag=('' if a.guidance=='pursuit' else a.guidance+'_')+f"flow{a.flow:g}_p{a.particles if a.particles is not None else 'base'}"+('' if a.ring==.35 else f'_ring{a.ring:g}')+('' if a.map_mm==0 else f'_map{a.map_mm:g}')+('' if a.pulse==1. else f'_pulse{a.pulse:g}')+('_contact' if a.contact_ok else '')+(f'_avoid{a.avoid[0]:g}g{a.avoid[1]:g}' if a.avoid else '')
    out=ens.B/'stress'; out.mkdir(exist_ok=True)
    path=out/f'{a.panel}_{tag}_{a.label}.json'
    assert not path.exists(),path
    exp.save_json(path,rows)
    print(a.label,a.panel,tag,dict(Counter(r['ending'] for r in rows)),flush=True)
