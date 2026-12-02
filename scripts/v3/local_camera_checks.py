"""Held-out fixed-weight action ablation and two-cluster shared-command passage probe."""
import argparse
import json
import multiprocessing as mp
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.local_camera_pilot import (PANEL, OUT, SEEDS, TOL, LAYOUTS, episode, network, config_from,
    SceneBuilder, BaseTask, FLOW_MODES, LysisEpisode, attach_variation, VesselGraph, ProjectedLumen, observation,
    references, rule_choice, bounded, endpoint_distance, line)

PAIR_DEADLINE = 40.


def fixed_weights(job):
    row, layout, method, seed, weights, reduced = job
    result, _ = episode((row, layout, method, 12, seed, weights, 0., False), retain_cardinals=reduced)
    return dict(result, seed=seed, allowed=8 if reduced else 12)


def pair_passage(job):
    row, gate = job
    config = config_from(row)
    scene = SceneBuilder(BaseTask(**row['task']))
    try:
        assert scene.base_task_hash == row['base_task_hash'] and config.hash(scene.base_task_hash) == row['configuration_hash']
        first, second = config.release_order[:2]
        ids = [first, second]
        stations = [config.release_stations[i] for i in ids]
        starts = scene.geometry[stations]
        release_at = config.release_times[second] - config.release_times[first]
        graph = VesselGraph(scene.probe)
        plan = config.key_path_points or graph.key_path_points(config, scene.targets)
        legs = [[k for k in plan[i][0][1:] if graph.dist[s,k] > TOL][:3] for i,s in zip(ids,stations)]
        assert all(legs)
        flow, pulse = FLOW_MODES[scene.task.flow_mode]
        ep = LysisEpisode(2, scene.task.anatomy, scene.task.seed, horizon=PAIR_DEADLINE, tpg=False, shield=False,
                          navigation=True, flow_inlet_mm_s=flow, dynamic_obstacle_count=scene.task.obstacles,
                          env_factory=scene.env_factory(stations))
        try:
            attach_variation(ep, scene.task.variation, pulse, 4)
            env = ep.env
            env.release(0)
            ep.sensor.track = starts.copy()
            walls = [ProjectedLumen(scene.geometry,env.transport.ends,scene.healthy_radius,start) for start in starts]
            observed = [0,0]
            scored = [0,0]
            actual_release = None
            normal = [np.array([0.,0.,1.]), np.array([0.,0.,1.])]
            command_log = [np.zeros(3)]
            previous_state = None
            remaining = 0
            wall = contact = 0.
            events = 0
            lost_any = False
            while True:
                now = env.elapsed_s
                est = ep.observe()
                # Only the controller's camera estimate advances the high-level waypoint cursor.
                for i, keys in enumerate(legs):
                    if i == 1 and actual_release is None:
                        continue
                    if observed[i] < len(keys) and est.measured_axes[i].all():
                        if np.linalg.norm(est.pos[i]-scene.geometry[keys[observed[i]]]) <= TOL:
                            observed[i] += 1
                if (actual_release is None and now+1.e-9 >= release_at and est.measured_axes[0].all()
                        and np.linalg.norm(est.pos[0]-starts[1]) >= 2.5
                        and (gate == 'scheduled' or observed[0] == len(legs[0]))):
                    actual_release = float(now)
                    env.release(1)
                active_tasks = [i for i in range(2) if (i==0 or actual_release is not None) and observed[i]<len(legs[i])]
                leader = active_tasks[0] if active_tasks else 0
                idx = min(observed[leader], len(legs[leader])-1)
                state = (leader, idx)
                pos = est.pos[leader]
                if state != previous_state or remaining == 0:
                    goal = scene.geometry[legs[leader][idx]]
                    stamp = round(est.frame_time_s/env.config.control_dt_s)
                    obs = observation(goal,pos,est.vel[leader],command_log[stamp],est.measured_axes[leader],
                                      now-est.frame_time_s,walls[leader].rays(pos),est.particles[leader])
                    moves,normal[leader] = references(goal-pos,normal[leader],12)
                    ref = pos+moves[rule_choice(obs,moves)]
                    previous_state, remaining = state,5
                remaining -= 1
                cmd = bounded(4.*(ref-pos)-.15*est.vel[leader])
                command_log.append(cmd)
                # One field proxy, same command sent to both; each cluster has its own passive response.
                ep.spacing.begin_step()
                _,_,term,trunc,info = env.step(ep.var.actuate(np.tile(cmd,(2,1))))
                ep.spacing.end_step()
                ep.var.observe_outcome(info)
                wall += float(sum(info['wall_contact_s']))
                contact += float(sum(info['particle_contact_s']))
                events += int(sum(info['particle_collision_events']))
                lost_any = bool(np.any(~env.active[:2] & ~env.parked))
                for i,keys in enumerate(legs):
                    if scored[i] >= len(keys) or not env.active[i]:
                        continue
                    key = keys[scored[i]]
                    if np.linalg.norm(env.positions_mm[i]-scene.geometry[key]) <= TOL and endpoint_distance(env,graph,key,i) <= TOL:
                        scored[i] += 1
                success = all(a==len(keys) for a,keys in zip(scored,legs)) and not lost_any
                if success or lost_any or term or trunc or env.elapsed_s >= PAIR_DEADLINE-1.e-8:
                    break
            spacing = ep.spacing.summary()
            return dict(task=scene.base_task_hash,config=row['configuration_hash'],anatomy=scene.task.anatomy,
                        gate=gate,ids=ids,legs=legs,scored=scored,observed=observed,expected_release_s=release_at,
                        release_s=actual_release,success=success,safe=success and wall<=1.e-12 and contact<=1.e-12 and events==0,
                        lost=lost_any,wall_s=wall,particle_s=contact,events=events,conflict=not spacing['spacing_compliant'],
                        violation_pair_s=spacing['spacing_violation_pair_s'],min_spacing=spacing['minimum_spacing_mm'],
                        time_s=env.elapsed_s if success else PAIR_DEADLINE)
        finally:
            ep.close()
    finally:
        scene.close()


def particle_ablation(pool, splits, out):
    jobs = []
    for method, seed in [('rule',0), *((m,s) for m in ('ppo','dqn') for s in SEEDS)]:
        weights = None
        if method != 'rule':
            ck = torch.load(out/f'{method}_12_{seed}.pt',map_location='cpu',weights_only=True)
            weights = {k:v.numpy() for k,v in ck['model'].items()}
        for row in splits['test']:
            if row['suite']=='ordinary':
                jobs.append((row,'near',method,12,seed,weights,0.,False))
    with (out/'without_particle_observation.jsonl').open('x') as f:
        for job,(result,_) in zip(jobs,pool.imap(partial(episode,hide_particles=True),jobs)):
            line(f,dict(result,seed=job[4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args()
    torch.set_num_threads(1)
    splits = json.loads(PANEL.read_text())
    with mp.get_context('fork').Pool(args.workers) as pool:
        jobs = []
        for method in ('dqn','ppo'):
            for seed in SEEDS:
                ck = torch.load(args.out/f'{method}_12_{seed}.pt',map_location='cpu',weights_only=True)
                weights = {k:v.numpy() for k,v in ck['model'].items()}
                for row in splits['validation']:
                    if row['suite']=='ordinary':
                        jobs.extend((row,layout,method,seed,weights,reduced) for layout in LAYOUTS for reduced in (False,True))
        with (args.out/'fixed_weights.jsonl').open('x') as f:
            for result in pool.imap(fixed_weights,jobs):
                line(f,result)
        jobs = [(row,g) for row in splits['test'] if row['suite']=='crossing' for g in ('scheduled','wait_passage')]
        with (args.out/'two_cluster.jsonl').open('x') as f:
            for result in pool.imap(pair_passage,jobs):
                line(f,result)
        particle_ablation(pool, splits, args.out)



if __name__ == '__main__':
    main()
