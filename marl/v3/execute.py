"""Execute a global configuration in the simulator with a fixed local controller.

Pipeline per 0.1 s control step (identical for every configuration arm):
  catheter release gate -> image observation (1-step latency) -> pure-pursuit rule toward the
  current target -> release-aware TPG hold -> SettleGuard -> wall SDF projection -> spacing shield
  -> patient-level actuation variation -> physics.
Only the configuration (N, release stations, allocation, release schedule) and the coordination
switch differ between arms.  A held cluster receives a zero command; in flow this is NOT station
keeping (it drifts), which the executed metrics include.
"""
from __future__ import annotations

import time

import numpy as np

from marl.v3 import assumptions as A
from marl.v3.metrics import FourMetricRecorder


def release_aware_tpg(env, tours, station_path, d_min, release_s):
    from marl.tpg_coordinator import TPGCoordinator

    class ReleaseAwareTPG(TPGCoordinator):
        """TPG whose offline schedule starts every cluster at its planned release time."""
        def __init__(self, *a, release_offsets=None, **kw):
            self._offsets = np.asarray(release_offsets, float)
            super().__init__(*a, **kw)

        def _timeline(self, i, waits):
            return super()._timeline(i, waits) + self._offsets[i]

    return ReleaseAwareTPG(env, [list(t) for t in tours], station_path, d_min_mm=d_min, dwell_s=0.,
                           release_offsets=release_s)


def run_configuration(scene, config, *, tpg=True, shield=True, record_trace=False, local='pursuit',
                      coordination=None, hold_mode='zero', controller_factory=None, latency_steps=1,
                      variation=None, wall_projection=True, waypoint_policy=None):
    """coordination in {none, tpg, stpg, ccbs, proposed} (default: tpg if tpg else none);
    hold_mode 'zero' (legacy zero command) or 'station' (PI position hold);
    controller_factory(ep, ctx) -> callable(ep, est, targets, rule, hold) giving local commands
    before wall projection (default: SettleGuard on the pursuit rule)."""
    from scripts.benchmark_lysis import LysisEpisode, SettleGuard
    from marl.deployable_sensing import DeployableConfig
    from marl.vessel_sdf import VesselSDF, project_local_commands
    from marl.v3.scene import FLOW_MODES, attach_variation
    if local in ('waypoint_dqn', 'centerline_dqn') and controller_factory is None and waypoint_policy is None:
        raise ValueError(f"{local} requires a trained waypoint_policy")
    cfg = A.load()
    task = scene.task
    n = int(config.n)
    deadline = float(cfg['mission']['deadline_s'])
    d_safe = float(cfg['safety']['d_safe_mm']); tol = float(cfg['safety']['arrival_tolerance_mm'])
    clear = float(cfg['deployment']['release_clearance_mm'])
    flow, pulsatile = FLOW_MODES[task.flow_mode]
    started = time.monotonic()
    ep = LysisEpisode(n, task.anatomy, task.seed, horizon=deadline, d_min=d_safe, sensing='image', shield=shield,
                      tpg=False, navigation=True, flow_inlet_mm_s=flow, dynamic_obstacle_count=task.obstacles,
                      sense_cfg=DeployableConfig(latency_steps=int(latency_steps)),
                      env_factory=scene.env_factory(config.release_stations))
    var_s = task.variation if variation is None else float(variation)
    if var_s > 0:
        attach_variation(ep, var_s, pulsatile, int(cfg['resources']['n_max']))
    env = ep.env
    tours = [list(t) for t in config.tours]
    owner = [None] * len(scene.targets)
    for i, tour in enumerate(tours):
        for t in tour:
            owner[t] = i
    if any(o is None for o in owner):
        raise ValueError('configuration does not cover every target')
    from marl.v3.coordination import StationKeeper, build, predicted_acyclic
    coordination = coordination or ('tpg' if tpg else 'none')
    rel = [x if x is not None else 0. for x in config.release_times]
    coord = sched = None
    acyclic = True
    if coordination != 'none' and n > 1:
        _, station_path = ep.bm._station_paths(env)
        coord, sched = build(coordination, env, tours, station_path, d_safe, rel, deadline)
        ep.coord = coord
        acyclic = predicted_acyclic(coord, rel)
    keeper = StationKeeper(n, float(env.config.control_dt_s))
    hold_anchor = np.full((n, 3), np.nan); drift_int = np.zeros(n); drift_max = np.zeros(n); held_s = np.zeros(n)
    ctx = dict(tours=tours, release_stations=list(config.release_stations), release_times=rel, d_safe=d_safe,
               deadline=deadline, n_targets=len(scene.targets))
    if controller_factory is not None:
        controller = controller_factory(ep, ctx)
    elif local in ('waypoint', 'waypoint_endpoints', 'waypoint_dqn', 'centerline_rule', 'centerline_dqn'):
        from marl.v3.waypoint_dqn import WaypointController
        controller = WaypointController(ep, ctx, config, policy=waypoint_policy,
                                        intermediate_keys=local != 'waypoint_endpoints', centerline=local.startswith('centerline_'))
    else:
        controller = SettleGuard(ep)
    from marl.v3.vessel_graph import VesselGraph
    _vg = VesselGraph(env) if (coordination == 'proposed' and n > 1) else None  # headway needs depths

    def sched_depth(est):
        return [float(_vg.depth[int(st)]) if _vg is not None else 0. for st in est.station]

    def finished_mask():
        return next_index >= np.asarray([len(t) for t in tours])
    sdf = VesselSDF(ep.sensor)
    rec = FourMetricRecorder(n, len(scene.targets), d_safe=d_safe, body_radius=float(env.config.robot_radius_mm),
                             deadline=deadline, tol=tol, target_owner=owner)
    next_index = np.zeros(n, int)
    current = np.asarray([t[0] for t in tours], int)
    order = list(config.release_order); rel_ptr = 0
    planned = [x if x is not None else 0. for x in config.release_times]
    release_pts = env.transport.points[np.asarray(config.release_stations, int)]
    trace = [] if record_trace else None
    done_env = False
    while True:
        t_now = float(env.elapsed_s)
        while rel_ptr < n:                                    # catheter: releases strictly in planned order
            c = order[rel_ptr]
            if t_now + 1e-9 < planned[c]:
                break
            others = [o for o in range(n) if env.active[o]]
            if any(np.linalg.norm(env.positions_mm[o] - release_pts[c]) < clear for o in others):
                break
            env.release(c); rec.mark_release(c, t_now); rel_ptr += 1
        est = ep.observe()
        targets = current.copy()
        finished = next_index >= np.asarray([len(t) for t in tours])
        targets[finished] = -1                               # delivered clusters stop (zero command)
        ep.navigation_targets = np.where(targets >= 0, targets, current)
        safe_targets = np.where(targets >= 0, targets, current)
        rule = ep.ctl.act(safe_targets, est)
        if sched is not None:
            sched.update(t_now, env.active[:n].copy())
        hold = coord.gate(est.pos, est.active) if coord is not None else np.zeros(n, bool)
        hold = np.asarray(hold, bool).copy() & env.active[:n]
        ctx.update(delivered=next_index >= np.asarray([len(t) for t in tours]), current=current.copy(),
                   hold=hold.copy(), t=t_now)
        guarded = np.asarray(controller(ep, est, safe_targets, rule, hold), float)
        frames = ep.ctl.frames(est)
        if sched is not None and getattr(sched, 'headway', None) is not None:
            depth = sched_depth(est)
            can_block = ~finished_mask()                 # a parked, delivered cluster never blocks
            extra = sched.headway.extra_hold(est, frames, guarded, lambda i: depth[i], t_now, can_block) & can_block
            hold |= extra & env.active[:n]
            ctx['hold'] = hold.copy()
        station = hold & (hold_mode == 'station')
        for i in range(n):
            if station[i]:
                guarded[i] = frames[i] @ keeper.command(i, est.pos[i])
            else:
                keeper.release(i)
        gate_mask = hold & ~station                 # zero-command holds only
        if wall_projection:
            cmd, _ = project_local_commands(guarded, est, targets, gate_mask, frames, sdf, ep.ctl.body)
        else:
            cmd = np.clip(guarded, -1., 1.)
            cmd[gate_mask | (targets < 0) | ~est.active] = 0.
        # per-cluster wall rewrite flags (project_local_commands only returns a count)
        pre = np.clip(np.asarray(guarded, float), -1., 1.)
        wall_rw = np.array([bool(est.active[i] and not gate_mask[i] and targets[i] >= 0 and
                                 np.linalg.norm(pre[i] - cmd[i]) > 1e-6) for i in range(n)])
        pre_shield = cmd.copy(); pre_shield[gate_mask] = 0.
        active_before = env.active[:n].copy()
        done_env, out = ep.step(est, cmd, gate_mask)
        shield_changed = np.linalg.norm(ep.prev_local - pre_shield, axis=1) > 1e-9
        info = ep.info
        dt = float(info['step_duration_s']); t_now = float(env.elapsed_s)
        _, lumen, radial, _ = env.transport.coordinates(env.positions_mm[:n], env.edges[:n], env.solution)
        clearance = lumen - radial - env.body_radius[:n]
        P_true = env.positions_mm[:n]
        for i in range(n):
            if hold[i] and env.active[i]:
                if not np.isfinite(hold_anchor[i]).all():
                    hold_anchor[i] = P_true[i]
                d = float(np.linalg.norm(P_true[i] - hold_anchor[i]))
                drift_int[i] += d * dt; drift_max[i] = max(drift_max[i], d); held_s[i] += dt
            else:
                hold_anchor[i] = np.nan
        dist = env._target_distances()[np.arange(n), current]
        newly = np.zeros(n)
        for i in range(n):
            if next_index[i] >= len(tours[i]) or not env.active[i]:
                continue
            if np.isfinite(dist[i]) and dist[i] <= tol:
                rec.mark_arrival(int(tours[i][next_index[i]]), t_now)
                newly[i] += 1.
                next_index[i] += 1
                if next_index[i] < len(tours[i]):
                    current[i] = tours[i][next_index[i]]
        delivered_mask = (next_index >= np.asarray([len(t) for t in tours])).astype(float)
        rec.update(t_now, dt, positions=env.positions_mm[:n], active=env.active[:n] & active_before,
                   wall_s=out['wall'], obstacle_contact_s=np.asarray(info.get('particle_contact_s', np.zeros(n)), float),
                   obstacle_events=np.asarray(info.get('particle_collision_events', np.zeros(n)), int),
                   lost_now=out['lost'], clearance=clearance, hold=hold, shield_changed=shield_changed,
                   wall_rewritten=wall_rw, cmd_world=ep.sent_world, actual_velocity=env.velocity_mm_s,
                   delivered_mask=delivered_mask)
        if hasattr(controller, 'after_step'):
            ctx.update(current=current.copy(), wall_clearance_mm=clearance)
            controller.after_step(ep, out, info, ctx, newly)
        if trace is not None:
            trace.append(dict(t=t_now, pos=env.positions_mm[:n].round(4).tolist(), active=env.active[:n].tolist(),
                              parked=env.parked.tolist(), hold=hold.tolist(), shield=shield_changed.tolist(),
                              wall_rw=wall_rw.tolist(), wall=np.asarray(out['wall']).round(4).tolist(),
                              clearance=np.asarray(clearance).round(4).tolist(),
                              cmd=np.asarray(ep.sent_world).round(4).tolist(),
                              vel=np.asarray(env.velocity_mm_s).round(4).tolist(), target=current.tolist()))
        all_done = bool(np.all(np.isfinite(rec.arrival)))
        remaining = [j for j in range(len(scene.targets)) if not np.isfinite(rec.arrival[j])]
        hopeless = bool(remaining) and all(np.isfinite(rec.lost_time[owner[j]]) for j in remaining)
        if all_done or hopeless or done_env or t_now >= deadline - 1e-9:
            break
    sp = ep.spacing.summary()
    summary = rec.summary(substep_violation_pair_s=float(sp['spacing_violation_pair_s']))
    summary.update(seconds=float(time.monotonic() - started), elapsed_s=float(env.elapsed_s),
                   tpg=bool(coord is not None), shield=bool(shield), coordination=coordination,
                   local=str(local), controller=type(controller).__name__,
                   hold_mode=hold_mode, latency_steps=int(latency_steps), variation_strength=float(var_s),
                   wall_projection=bool(wall_projection),
                   tpg_zones=len(coord.zones) if coord is not None else 0,
                   schedule_acyclic=bool(acyclic),
                   schedule_switches=int(getattr(sched, 'switches', 0)) if sched is not None else 0,
                   headway_holds=int(sched.headway.holds) if getattr(sched, 'headway', None) is not None else 0,
                   headway_timeouts=int(sched.headway.timeouts) if getattr(sched, 'headway', None) is not None else 0,
                   headway_chained_drops=int(sched.headway.chained) if getattr(sched, 'headway', None) is not None else 0,
                   headway_holds_in_violation=int(sched.headway.holds_in_violation) if getattr(sched, 'headway', None) is not None else 0,
                   headway_given_up=int(sched.headway.given_up) if getattr(sched, 'headway', None) is not None else 0,
                   schedule_solves=int(getattr(sched, 'solves', 0)) if sched is not None else 0,
                   schedule_predicted_deadlocks=int(getattr(sched, 'predicted_deadlocks', 0)) if sched is not None else 0,
                   ccbs_fallback_to_tpg=bool(getattr(sched, 'fallback_to_tpg', False)),
                   hold_drift_mean_mm=float(drift_int.sum() / held_s.sum()) if held_s.sum() > 0 else None,
                   hold_drift_max_mm=float(drift_max.max()) if held_s.sum() > 0 else None)
    if hasattr(controller, 'finish'):
        controller.trajectories = controller.finish(summary)
        summary.update(candidate_counts=getattr(controller, 'choice_counts', np.zeros(0)).tolist(),
                       decision_time_s=float(getattr(controller, 'decide_time', 0.)))
    ep.close()
    return summary, trace
