"""Paired episode returns from the first camera-observed expert disagreement segment."""
import hashlib
import json

import numpy as np

from scripts.v3 import camera_world_replay as rp

WEIGHTS = (0., .25, .5, .75, 1.)
EQUAL = WEIGHTS.index(.5)
OUT = rp.OUT / 'counterfactual_gate'


def disagreement(x):
    qr, ppo = x[40:43], x[43:46]
    norms = np.linalg.norm(qr) * np.linalg.norm(ppo)
    return bool(norms > 1e-8 and x[49] >= .08 and qr @ ppo <= np.cos(np.deg2rad(8.)) * norms)


def digest_values(digest, *values):
    for value in values:
        digest.update(np.ascontiguousarray(value).tobytes())


class Segment:
    """Hold one selected weight on the first consecutive run of disagreement options."""
    def __init__(self, select):
        self.select = select
        self.started = self.closed = False
        self.action = EQUAL
        self.features = None
        self.trigger = None
        self.decisions = self.eligible = self.duration = 0
        self.first_command = False

    def __call__(self, x):
        self.decisions += 1
        eligible = disagreement(x)
        self.eligible += int(eligible)
        if self.closed:
            return EQUAL
        if not eligible:
            self.closed = self.started
            return EQUAL
        if not self.started:
            self.started = self.first_command = True
            self.features = x.copy()
            self.action = self.select(x)
        self.duration += 1
        return self.action


def episode(index, split, select, *, audit=False):
    row, team, flow = rp.exp.nav.random_route(index, split)
    i = int(team[-1])
    segment = Segment(select)
    policy = rp.CameraController(segment, ppo_weights=WEIGHTS)
    prefix = hashlib.sha256()
    near = 0.
    trigger_time = None

    def camera(obs, moves, masks, pos, goal):
        if audit and not segment.started:
            digest_values(prefix, obs, masks, pos, goal)
        return policy.transform(obs, moves, masks, pos, goal)

    def command(now, ep, est, requests, sent, done):
        nonlocal trigger_time
        if not segment.started:
            digest_values(prefix, now, sent)
        elif segment.first_command:
            segment.first_command = False
            env, var = ep.env, ep.var
            # The chosen command has not yet entered the actuator. Include the initial
            # tick, all bodies and the camera/actuator RNG states before applying it.
            digest_values(prefix, now, env.positions_mm, env.velocity_mm_s, env.edges,
                          env.active, env.masses, var.u_eff, var.log_drift, var.touch,
                          var.flow_mean, est.pos, est.vel, segment.features)
            for rng in (ep.sensor.rng, ep.sensor.overview_rng, var.rng):
                prefix.update(json.dumps(rng.bit_generator.state, sort_keys=True).encode())
            segment.trigger, trigger_time = prefix.hexdigest(), now

    def physics(env, info, dist, velocity):
        nonlocal near
        if segment.started and not segment.closed:
            _, radius, radial, _ = env.transport.coordinates(env.positions_mm[i:i+1], env.edges[i:i+1], env.solution)
            gap = radius[0] - radial[0] - env.body_radius[i]
            near += float(info['step_duration_s']) * np.clip(1 - gap / .22, 0, 1)

    result, _, _ = rp.exp.nav.episode(row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + index,
                                      first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.50,
                                      candidate_transform=camera, on_command=command if audit else None,
                                      on_physics=physics if audit and split == 'train' else None)
    ending = result['ending']
    if ending not in rp.TERMINAL[1:] or result['safe'] != (ending == 'success'):
        raise ValueError('Unexpected first-contact episode ending')
    record = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                  start=row['starts'][i], target=row['targets'][i], flow=flow, ending=ending,
                  actual_s=result['elapsed_s'], time_s=result['time_s'], deadline_s=result['deadline_s'],
                  action=segment.action, opportunities=segment.eligible, decisions=segment.decisions,
                  segment_options=segment.duration)
    if audit:
        record.update(prefix=segment.trigger, trigger_s=trigger_time, near_s=near)
    return record, segment.features


def branch_route(job):
    case, split = job
    base, x = episode(case['index'], split, lambda _: EQUAL, audit=True)
    rp.prior.old.checked([base], [case])
    records = [base] * len(WEIGHTS)
    if x is not None:
        for action in range(len(WEIGHTS)):
            if action == EQUAL:
                continue
            run, other_x = episode(case['index'], split, lambda _: action, audit=True)
            if run['prefix'] != base['prefix'] or not np.array_equal(x, other_x):
                raise ValueError(f'Counterfactual state mismatch on {case["index"]}')
            records[action] = run
    return dict(case=case, x=x.tolist() if x is not None else None, runs=records)
