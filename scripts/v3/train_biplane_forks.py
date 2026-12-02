"""Adapt the unweighted optical Double-DQN to visually sensed fork-centre guidance."""
from collections import deque
import copy
import csv
from functools import partial
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp
from scripts.v3 import full_navigation_episode as fne

OUT=exp.OUT/'biplane_guidance_1p50'/'forks_dqn_long'
BATCH=40
STEPS=96
BUDGET=10000
SEED=11301
START=exp.OUT/'optical_10000.pt'
run_case=partial(exp.rollout,active_speed_mm_s=1.5,image_guidance='forks')


def route_key(row):
    return (row['anatomy'],int(row['start']),int(row['target']))


def assess(pool,model_path,panel,arm='optical'):
    jobs=[(arm,r['index'],'test',str(model_path),0.,0) for r in panel]
    rows=[row for row,_ in pool.imap(run_case,jobs,chunksize=1)]
    assert all(all(row[k]==v for k,v in case.items()) for row,case in zip(rows,panel,strict=True))
    return rows


def run(direct=False, variant=None, workers=20, device='cpu', budget=BUDGET, guidance='forks', focus=None, seed=SEED, map_mm=0., particles=None, contact_ok=False, init=None):
    global run_case
    # Forked workers inherit the guidance used for training and assessment.
    run_case=partial(exp.rollout,active_speed_mm_s=1.5,image_guidance=guidance)
    if map_mm or particles is not None or contact_ok:
        # Roadmap registration error: fixed amplitude on assessment routes, uniform in [0, map_mm] on training routes.
        # particles: flow-advected particles per scene; contact_ok: sliding wall contact is costed but not terminal.
        load_net=exp.load_net
        from scripts.v3 import stress_eval as se
        exp.load_net=load_net  # the ensemble evaluator replaces it on import
        se.STRESS.update(flow=1.,particles=particles,ring=.35,map_mm=map_mm,contact_ok=contact_ok)
        run_case=partial(se.misregistered,partial(exp.rollout,active_speed_mm_s=1.5,image_guidance=guidance))
    arm=variant or ('direct' if direct else 'optical')
    centered=arm in exp.centered.ARMS
    direct=centered or arm in exp.DIRECT_ARMS
    output=OUT.with_name(f'{guidance}_dqn_'+arm) if direct else OUT
    assert guidance=='forks' or (direct and arm in exp.centered.ARMS)
    if budget!=BUDGET:
        # Longer runs get their own directory so the matched-budget runs stay intact.
        output=output.with_name(f'{output.name}_b{budget}')
    # Failure-focused runs draw half of every batch from training routes the rule fails.
    hard=[]
    if map_mm:
        output=output.with_name(f'{output.name}_map{map_mm:g}')
    if particles is not None:
        output=output.with_name(f'{output.name}_p{particles}')
    if contact_ok:
        output=output.with_name(f'{output.name}_contact')
    if seed!=SEED:
        output=output.with_name(f'{output.name}_s{seed}')
    if init:
        output=output.with_name(f'{output.name}_init')
    if focus:
        hard=[r['index'] for r in json.loads(Path(focus).read_text()) if r['ending']!='success']
        output=output.with_name(f'{output.name}_focus')
    output.mkdir(exist_ok=True)
    (output/'batches').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    live=arm in exp.centered.LIVE
    # Liveness arms keep several batches of decisions and explore less under first-contact termination.
    capacity,eps0,eps_end=(20000,.30,6000) if live else (6400,.65 if direct else .13,8000)
    if arm in exp.centered.PRIOR:
        # The rule-initialized residual starts competent; random actions mostly end episodes early.
        eps0=.15
    if init:
        # Fine-tuning a policy trained in the nominal scenes; exploration as for the rule-initialized residual.
        eps0=.15
    # Exploration decays over the same fraction of a longer budget.
    eps_end=eps_end*budget//BUDGET
    if direct:
        policy=exp.centered.CameraQ(arm) if centered else exp.direct_model(arm)
        if init:
            policy.load_state_dict(torch.load(init,map_location='cpu',weights_only=True))
        if centered:
            policy.to(device)
    else:
        policy=exp.Q('optical')
        assert not policy.risk_aware
        policy.load_state_dict(torch.load(START,map_location='cpu',weights_only=True))
    target=copy.deepcopy(policy)
    optimizer=torch.optim.Adam((p for p in policy.parameters() if p.requires_grad),lr=.0004)
    buffer=deque(maxlen=capacity)
    panels=json.loads((exp.OUT/'panels.json').read_text())
    valid=panels['validation']; test=panels['confirm']
    assert len(valid)==192 and len(test)==768
    held={route_key(r) for r in valid+test}
    held_seeds={r['scene_seed'] for r in valid+test}
    assert len(held)==len(held_seeds)==960
    frozen_sha=None if direct else hashlib.sha256(START.read_bytes()).hexdigest()
    details=dict(locked_hold=True,central_band_r_over_R=.5,bend_weight=.25,near_bend_mm=.75,
                 bend_deg=35,cnn=arm in exp.centered.CNN,flow=arm in exp.centered.FLOW,image_candidates=arm in exp.centered.IMAGE,device=device) if centered else {}
    if centered:
        details['policy_semantics'] = 'residual_pursuit_prior' if arm in exp.centered.PRIOR else 'direct_action_value'
        details['pursuit_action_prior'] = arm in exp.centered.PRIOR
    exp.save_json(output/'protocol.json',dict(**details,budget=budget,training_seed=seed,nominal_speed_mm_s=1.5,
        initial_weights=init if direct else str(START),initial_sha256=frozen_sha,arm=arm,rule_score_bonus=0,
        rule_prior_kappa=exp.centered.PRIOR.get(arm),focus_routes=focus,focus_route_count=len(hard),focus_fraction=.5 if hard else 0.,rule_prior_floor=exp.centered.PRIOR_FLOOR if arm in exp.centered.PRIOR else None,
        initial_epsilon=eps0,epsilon_decay_episodes=eps_end,replay_capacity=capacity,
        timeout_return=-14. if live else -10.,
        map_error_mm=map_mm,particles_per_scene=particles,wall_contact_terminal=not contact_ok,map_error_training='uniform per route in [0, map_error_mm]' if map_mm else None,collision_return=exp.centered.SAFE_COLLISION_RETURN if arm in exp.centered.SAFE else -14.,
        **(dict(live_time_cost_per_s=fne.LIVE_TIME_COST,live_hold_cost=fne.LIVE_HOLD_COST,
                live_free_holds=fne.LIVE_FREE_HOLDS) if live else {}),
        guidance=guidance,episodes_per_batch=BATCH,gradient_steps_per_batch=STEPS,
        validation_routes=192,test_routes=768,additional_training_index_start=400000+20000*(seed-SEED),
        selection_order=['most safe','fewest collisions','least mean scored time','earliest epoch']))
    resume=output/'resume.pt'
    n=0
    validation=[]
    def save():
        exp.nav.atomic_save(resume,dict(n=n,policy=policy.state_dict(),target=target.state_dict(),
            optimizer=optimizer.state_dict(),buffer=list(buffer),rng=rng.bit_generator.state,
            validation=validation,initial_sha256=frozen_sha))
    if resume.exists():
        state=torch.load(resume,weights_only=False,map_location='cpu')
        assert state['initial_sha256']==frozen_sha
        n=state['n'];validation=state['validation']
        policy.load_state_dict(state['policy']);target.load_state_dict(state['target'])
        optimizer.load_state_dict(state['optimizer']);buffer.extend(state['buffer']);rng.bit_generator.state=state['rng']
        del state
    def log(msg):
        print(msg,flush=True)
        exp.save_text(output/'STATUS.md',msg+'\n')
    def weight(k):return output/f'{arm}_{guidance}_{k}.pt'
    with get_context('fork').Pool(workers) as pool:
        while True:
            if n%1000==0 and all(r['episodes']!=n for r in validation):
                exp.nav.atomic_save(weight(n),policy.state_dict())
                rows=assess(pool,weight(n),valid,arm)
                validation.append(dict(episodes=n,safe=sum(r['ending']=='success' for r in rows),
                    collision=sum(r['ending']=='collision' for r in rows),
                    mean_scored_s=float(np.mean([r['time_s'] for r in rows]))))
                exp.table(output/'validation.csv',validation)
                save()
                log(f"{n}/{budget} episodes, validation {validation[-1]['safe']}/192")
            if n==budget: break
            # Use unique weight paths: worker inference models are cached by path.
            snapshot=weight(n)
            exp.nav.atomic_save(snapshot,policy.state_dict())
            eps=max(.025,eps0*(1-n/eps_end))
            jobs=[(arm,hard[(j//2)%len(hard)] if hard and j%2 else 400000+20000*(seed-SEED)+j,'train',str(snapshot),eps,j) for j in range(n,n+BATCH)]
            batch=[]
            for row,tr in pool.imap(run_case,jobs,chunksize=1):
                assert route_key(row) not in held and row['scene_seed'] not in held_seeds
                assert exp.nav.test_route(*route_key(row)) is False
                assert tr and len(tr)==row['decisions']
                batch.append(row)
                buffer.extend(tr)
            update=exp.centered.update_camera if centered else exp.nav.update
            update(policy,target,optimizer,buffer,rng,STEPS)
            assert all(torch.isfinite(p).all() for p in policy.parameters())
            n+=BATCH
            exp.save_json(output/'batches'/f'{n:05d}.json',batch)
            if n==BATCH or n%200==0:save()
            if n==BATCH or n%200==0:log(f'{n}/{budget} episodes, {n//BATCH*STEPS} gradient updates')
        # Select on validation; epoch 0 is recorded as the frozen reference.
        trained=[v for v in validation if v['episodes']>0]
        best=max(trained,key=lambda v:(v['safe'],-v['collision'],-v['mean_scored_s'],-v['episodes']))
        exp.save_json(output/'selection.json',best)
        rows=assess(pool,weight(best['episodes']),test,arm)
    exp.save_json(output/'confirm.json',rows)
    # Archived baselines on the same panel under the same guidance.
    source,keep=('forks_routes.csv',None) if guidance=='forks' else ('paired_routes.csv',guidance)
    if guidance=='pursuit':
        # The pursuit baseline is archived separately; paired comparison is done offline.
        log(f"Finished {budget} episodes, checkpoint {best['episodes']}, confirmation {sum(r['ending']=='success' for r in rows)}/768")
        return
    with (output.parent/source).open() as f:
        archive={(r['method'],int(r['index'])):r for r in csv.DictReader(f) if keep is None or r['guidance']==keep}
    summary=[]
    for baseline in ('rule','optical'):
        ref=[archive[baseline,r['index']] for r in test]
        assert all(all(str(row[k])==str(v) for k,v in case.items()) for row,case in zip(ref,test,strict=True))
        metrics=exp.scores(arm,best['episodes'],ref,rows)
        summary.append(dict(reference=baseline,**metrics))
    if direct and guidance=='forks':
        previous=json.loads((OUT/'confirm.json').read_text())
        assert all(all(r[k]==case[k] for k in case) for r,case in zip(previous,test,strict=True))
        summary.append(dict(reference='trained_residual',**exp.scores(arm,best['episodes'],previous,rows)))
    exp.table(output/'comparison.csv',summary)
    log(f"Finished {budget} episodes, checkpoint {best['episodes']}, confirmation {summary[0]['safe']}/768")


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct',action='store_true',help='Train a direct waypoint Q head from random initialization.')
    parser.add_argument('--variant', choices=exp.DIRECT_ARMS+exp.centered.ARMS)
    parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--guidance',choices=('forks','waypoints','pursuit'),default='forks')
    parser.add_argument('--budget',type=int,default=BUDGET,help='Training episodes; a multiple of 1000.')
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--map-mm',type=float,default=0.,help='Pursuit roadmap registration error amplitude.')
    parser.add_argument('--particles',type=int,help='Flow-advected particles per scene (default: scene default).')
    parser.add_argument('--contact-ok',action='store_true',help='Sliding wall contact is costed but does not end the episode.')
    parser.add_argument('--init',help='Initial weights for a direct arm (fine-tuning).')
    parser.add_argument('--focus',help='Rule results on training routes; failures fill half of each batch.')
    args=parser.parse_args()
    assert args.budget%1000==0
    run(args.direct,args.variant,args.workers,args.device,args.budget,args.guidance,args.focus,args.seed,args.map_mm,args.particles,args.contact_ok,args.init)
