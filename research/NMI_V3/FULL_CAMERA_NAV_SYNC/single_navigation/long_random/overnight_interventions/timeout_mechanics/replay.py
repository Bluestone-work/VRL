"""Replay original timeouts and the lost cluster. Run with navrl Python from the repo root."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from environments.mca_physical_env import bound_command
from scripts.v3 import overnight_intervention_dqn as experiment

nav = experiment.nav
out = Path(__file__).resolve().parent
data = experiment.OUT
checkpoint = str(data / 'risk_aware_1000.pt')


def bend_stations(graph, path):
    """Stations with a 30 degree heading change over up to 1 mm on either side."""
    points = graph.points[path]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    before = np.column_stack([np.interp(arc - 1, arc, col) for col in points.T])
    after = np.column_stack([np.interp(arc + 1, arc, col) for col in points.T])
    a, b = points - before, after - points
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.asarray(path)[(norms > .01) & ((a*b).sum(axis=1) < np.cos(np.pi/6)*norms)]


def replay(job):
    archived, mode = job
    idx = archived['index']
    row, team, flow = nav.random_route(idx, 'test')
    i = int(team[-1])
    target = row['targets'][i]
    assert (row['task']['seed'],row['task']['anatomy'],row['starts'][i],target,flow) == tuple(
        archived[k] for k in ('scene_seed','anatomy','start','target','flow'))
    scene, graph = nav.scene_graph(json.dumps(row['task'],sort_keys=True))
    path = row['paths'][i]
    bends = bend_stations(graph, path)
    # Distance along lumen to the nearest planned bend or any anatomical junction.
    landmarks = np.union1d(bends, np.flatnonzero(graph.degree >= 3)).astype(int)
    dist_landmark = graph.dist[:, landmarks].min(axis=1) if len(landmarks) else np.full(graph.n, np.inf)
    sensor = experiment.Inputs()
    samples = []
    current = {}
    def command(t, ep, est, requests, cmd, done):
        env = ep.env
        if t == 0:
            if mode == 'extra60s':
                env.config = replace(env.config, episode_duration_s=env.config.episode_duration_s+60.)
            if mode == 'speed1p5':
                env.config = replace(env.config, robot_speed_mm_s=1.5)
            if mode == 'zero_flow':
                ep.var.q = lambda stamp: 0.
            if mode == 'baseline':
                step = env.step
                def record_step(action):
                    current['drive'] = bound_command(action, env.config.command_speed)[i]*env.config.robot_speed_mm_s
                    return step(action)
                env.step = record_step
        if mode != 'baseline':
            return
        e = env.edges[i]
        p = env.positions_mm[i:i+1]
        a,b = env.transport.ends[e]
        _, radius, radial, frac = env.transport.coordinates(p,env.edges[i:i+1],env.solution)
        gap = max(0., radius[0]-radial[0]-env.body_radius[i])
        floor = env.transport.lubrication_floor
        current['cap'] = env.config.robot_speed_mm_s*(floor+(1-floor)*np.clip(gap/(4*env.body_radius[i]),0,1))
        current['axis'] = env.transport.direction[e]*np.sign(graph.dist[a,target]-graph.dist[b,target])
        length = env.transport.length[e]
        current['near'] = min(dist_landmark[a]+frac[0]*length,dist_landmark[b]+(1-frac[0])*length)<=1.
        current['sat'] = np.linalg.norm(cmd) >= .99
        current['time'] = t
    def physics(env, info, geo, flow_at_start):
        f = flow_at_start[i] @ current['axis']
        cap = current['cap']
        drive = (current['drive'] @ current['axis']) * cap/env.config.robot_speed_mm_s
        samples.append((current['time'],geo[i],f,cap,drive,float(current['near']),float(current['sat'])))
    result, _, _ = nav.episode(row,flow,team,'dqn',12,experiment.load_net('risk_aware',checkpoint),
        nav.SEED+idx, first_contact_ends=True, visual_features=sensor,on_decision=sensor.decided,
        on_command=command,on_physics=physics if mode=='baseline' else None)
    ending = result['ending']
    if ending=='collision':
        ending = 'wall' if result['wall_s']>0 else 'particle'
    metrics = dict(index=idx,anatomy=archived['anatomy'],flow=flow,mode=mode,ending=ending,
                   elapsed_s=result['elapsed_s'],deadline_s=result['deadline_s']+(60. if mode=='extra60s' else 0.),length_mm=row['length_mm'][i])
    if mode != 'baseline':
        return metrics
    assert (ending,sum(result['action_counts'][i]),sensor.changes)==(archived['ending'],archived['decisions'],archived['changes'])
    s=np.array(samples)
    if '--plot-examples' in sys.argv:
        return s
    t,geo,f,cap,drive,near,sat=s.T
    dt=scene.probe.config.control_dt_s
    start_geo=np.r_[row['length_mm'][i],geo[:-1]]
    d=np.maximum(0,np.arange(len(t))-round(2/dt)+1)
    rewind=geo-start_geo[d]
    # Anchor a 2 s retreat at its start, near a landmark and exposed to adverse flow.
    retreat=(t-t[d]>=2-dt-1e-6)&(rewind>=.2)
    near_back=retreat & (near[d]>0)
    opposed=np.r_[0.,np.cumsum(f<0)]
    turn_flow=near_back & ((opposed[np.arange(len(t))+1]-opposed[d])>=.5*(np.arange(len(t))+1-d))
    tail=t>=max(t[0],t[-1]-2+dt-1e-6)
    metrics.update(remaining_mm=geo[-1],progress_final2_mm=-rewind[-1],peak_opposing_mm_s=max(0,-min(f)),
        seconds_flow_above_nominal=dt*np.sum(f < -1.),seconds_flow_above_local_cap=dt*np.sum(f < -cap),
        final2_mean_flow_mm_s=f[tail].mean(),final2_mean_cap_mm_s=cap[tail].mean(),
        final2_mean_drive_mm_s=drive[tail].mean(),final2_command_saturated_fraction=sat[tail].mean(),
        final2_nominal_unreachable_fraction=np.mean(f[tail]<-1.),final2_local_unreachable_fraction=np.mean(f[tail]<-cap[tail]),
        max_2s_retreat_mm=max(0,max(rewind)),turn_or_fork_retreat=int(near_back.any()),
        turn_or_fork_retreat_opposed=int(turn_flow.any()),final2_near_fraction=near[tail].mean())
    return metrics


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=[r for r in json.loads((data/'confirm_risk_aware_risk_aware_1000.json').read_text()) if r['ending'] in ('timeout','lost')]
    if '--plot-examples' in sys.argv:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 5.8), layout='constrained')
        for col, (idx, label) in enumerate(((280702, 'Carotid bifurcation, abrupt flow increase'),
                                             (280708, 'Iliac vein, long route'))):
            record = next(r for r in rows if r['index']==idx)
            t,geo,f,cap,drive,near,sat = replay((record,'baseline')).T
            ax = axes[0,col]
            ax.plot(t, drive, label='Effective drive', color='#236c9c')
            ax.plot(t, f, label='Blood flow', color='#c55e20')
            ax.plot(t, drive+f, label='Combined', color='#227653', linewidth=1.)
            ax.axhline(0, color='0.25', linewidth=.65)
            if col == 0: ax.legend(fontsize=8,loc='lower left')
            ax.set_title(f'{label}  |  {idx}', fontsize=10)
            ax.set_ylabel('Toward target (mm/s)')
            ax=axes[1,col]
            ax.plot(t, geo, color='#33465e')
            ax.set(xlabel='Elapsed time (s)',ylabel='Remaining vessel distance (mm)',ylim=(0,None))
            for a in axes[:,col]:
                a.grid(alpha=.15)
        fig.savefig(out/'failure_traces.png',dpi=170)
        sys.exit(0)
    extended = '--extended-only' in sys.argv
    modes = ('extra60s',) if extended else ('baseline','speed1p5','zero_flow')
    jobs=[(r,m) for r in rows for m in modes]
    results=[]
    with ProcessPoolExecutor(int(os.environ.get('REPLAY_WORKERS','16'))) as pool:
        for i,result in enumerate(pool.map(replay,jobs,chunksize=1)):
            results.append(result)
            if (i+1)%24==0: print(i+1,'/',len(jobs),flush=True)
    destination=out/('extra60s.csv' if extended else 'paired_replays.csv')
    with destination.with_suffix('.tmp').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    destination.with_suffix('.tmp').replace(destination)
