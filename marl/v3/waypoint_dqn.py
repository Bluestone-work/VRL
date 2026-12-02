"""3-D centreline key points, discrete local goals and bounded continuous tracking."""
from collections import deque
from itertools import product

import numpy as np
import torch
from torch import nn

from marl.v3.centerline_actions import DEFAULT_STRIDE_MM, CenterlineActions, centerline_action_ids, centerline_risk, screen_diagonals
from marl.v3.vessel_graph import VesselGraph
from marl.vessel_sdf import VesselSDF


# Unit-length 26-neighbour lattice in the vessel's local frame, plus station keeping.
DIRECTIONS = np.asarray([d for d in product((-1, 0, 1), repeat=3) if any(d)], dtype=float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
DIRECTIONS = np.vstack([DIRECTIONS, np.zeros(3)])
WAIT = len(DIRECTIONS) - 1
HISTORY = 4
FEATURES = 24
HORIZON_STEPS = 5
# Per second of physical contact or normalised near-obstacle exposure.
REWARD_COSTS = {'contact': (2., 0.), 'clearance': (0., 1.), 'combined': (2., 1.)}
WARNING_MM = .20


def clearance_costs(env, n, wall_gap):
    """Post-step training labels from wall and closest active particle surface gaps."""
    active_particles = np.flatnonzero(env.active[n:]) + n
    particle_gap = np.full(n, np.inf)
    if len(active_particles):
        gap = np.linalg.norm(env.positions_mm[:n, None] - env.positions_mm[active_particles], axis=2)
        gap -= env.body_radius[:n, None] + env.body_radius[active_particles]
        particle_gap = gap.min(axis=1)
    return np.clip(1. - np.stack((wall_gap, particle_gap)) / WARNING_MM, 0., 1.) ** 2


class WaypointQ(nn.Module):
    """Dueling Double-DQN uses only a trailing window available at the decision time."""
    def __init__(self, *, centerline=False, action_ids=None, observation_size=None):
        super().__init__()
        if action_ids is not None and not centerline:
            raise ValueError('action_ids require the centerline action space')
        self.action_ids = centerline_action_ids(action_ids) if centerline else None
        n_actions = len(self.action_ids) if centerline else len(DIRECTIONS)
        input_size = observation_size or (FEATURES + (2 if centerline else 0))
        self.encoder = nn.LSTM(input_size, 32, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(32 + n_actions, 64), nn.ReLU())
        self.value = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, n_actions)

    def forward(self, history, mask):
        output, _ = self.encoder(history)
        z = self.fusion(torch.cat([output[:, -1], mask.float()], dim=1))
        a = self.advantage(z)
        valid_mean = (a * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        return (self.value(z) + a - valid_mean).masked_fill(~mask, -1e8)


def bounded(vector):
    return vector / max(1., np.linalg.norm(vector))


def nearest(tracks):
    if not tracks:
        return np.zeros(3), np.zeros(3), 0.
    offset, velocity = min(tracks, key=lambda track: np.linalg.norm(track[0]))
    return offset, velocity, 1.


class WaypointController:
    def __init__(self, ep, ctx, config, *, policy=None, epsilon=0., seed=0, collect=False, intermediate_keys=True,
                 centerline=False, stride=DEFAULT_STRIDE_MM, action_ids=None, adaptive_diagonals=False, reward_design='contact'):
        self.contact_weight, self.clearance_weight = REWARD_COSTS[reward_design]
        self.exposure_s = np.zeros(2)
        self.ctx = ctx
        self.graph = VesselGraph(ep.env)
        self.sdf = VesselSDF(ep.sensor)
        self.plan = config.key_path_points or self.graph.key_path_points(config, ep.env.clot_stations)
        if not intermediate_keys:
            self.plan = [[[leg[0], leg[-1]] for leg in legs] for legs in self.plan]
        self.legs = [dict(zip(tour, legs)) for tour, legs in zip(config.tours, self.plan)]
        self.target = [None] * ep.n
        self.key_index = np.zeros(ep.n, int)
        self.local_goal = np.zeros((ep.n, 3))
        self.remaining = np.zeros(ep.n, int)
        self.history = [deque(maxlen=HISTORY) for _ in range(ep.n)]
        self.pending = [None] * ep.n
        self.transitions = []
        self.centerline = CenterlineActions(ep.n, stride) if centerline else None
        if action_ids is None and isinstance(policy, WaypointQ):
            action_ids = policy.action_ids
        if action_ids is not None and not centerline:
            raise ValueError('action_ids require the centerline action space')
        self.action_ids = centerline_action_ids(action_ids) if centerline else None
        if isinstance(policy, WaypointQ) and self.action_ids != policy.action_ids:
            raise ValueError('network and controller action IDs must match')
        self.adaptive_diagonals = adaptive_diagonals
        if adaptive_diagonals and self.action_ids != centerline_action_ids():
            raise ValueError('adaptive diagonals require the full centerline catalog')
        self.adaptive_counts = dict(decisions=0, risk=0, reduced=0, fallback=0, masked_options=0)
        self.choice_counts = np.zeros(len(self.action_ids) if centerline else len(DIRECTIONS), int)
        self.policy, self.epsilon, self.collect = policy, epsilon, collect
        self.rng = np.random.default_rng(seed)
        self.safe_distance = ctx['d_safe']
        self.body = ep.ctl.body

    def guide(self, i, target, est):
        graph = self.graph
        keys = self.legs[i][target]
        if self.target[i] != target:
            self.target[i] = target
            self.key_index[i] = min(1, len(keys) - 1)
            self.remaining[i] = 0
            self.history[i].clear()
        pos, station = est.pos[i], int(est.station[i])
        idx = self.key_index[i]
        # Both topology and physical proximity must agree before advancing past a junction.
        stations = [station]
        if self.centerline is not None and self.centerline.stations[i] is not None:
            stations.append(self.centerline.stations[i])
        while (idx < len(keys) - 1 and min(graph.dist[s, keys[idx]] for s in stations) <= .55
               and np.linalg.norm(pos - graph.points[keys[idx]]) <= .65):
            idx += 1
        if idx != self.key_index[i]:
            self.key_index[i] = idx
            self.remaining[i] = 0
        key = keys[idx]
        path = graph.path(station, key)
        look = 0
        while look + 1 < len(path) and graph.dist[station, path[look]] < .6:
            look += 1
        return graph.points[path[look]] - pos, graph.points[key] - pos

    def geometry_mask(self, pos, moves, edge):
        # Conservative union of the mapped edge and connected neighbours; sample the swept segment.
        sdf = self.sdf
        edges = sdf.neigh[int(edge)]
        samples = pos + moves[:, None, :] * np.array([.25, .5, .75, 1.])[None, :, None]
        rel = samples[:, :, None, :] - sdf.a[edges]
        t = np.clip(np.einsum('afed,ed->afe', rel, sdf.ab[edges]) / sdf.l2[edges], 0., 1.)
        radial = rel - t[..., None] * sdf.ab[edges]
        clear = sdf.r0[edges] + t * (sdf.r1[edges] - sdf.r0[edges]) - np.linalg.norm(radial, axis=-1)
        return (clear.max(axis=-1) >= self.body).all(axis=-1)

    def end_transition(self, i, history=None, mask=None):
        p = self.pending[i]
        if p is not None:
            terminal = history is None
            self.transitions.append((p['history'], p['mask'], p['action'], p['reward'],
                                     p['history'] if terminal else history, p['mask'] if terminal else mask,
                                     0. if terminal else .995 ** p['duration']))
            self.pending[i] = None

    def choose_centerline_rule(self, i, est, moves, mask, others, horizon, clearance):
        obstacles = [(r, v + est.vel[i]) for r, v in est.particles[i]]
        peer_tracks = [(est.pos[j] - est.pos[i], est.vel[j]) for j in others]
        scores = self.centerline.rule_scores(moves, obstacles, peer_tracks, horizon, self.safe_distance, self.body)
        return int(np.argmax(np.where(mask, scores, -np.inf)))

    def choose_policy_action(self, history, mask):
        with torch.no_grad():
            scores = self.policy(torch.from_numpy(history[None]), torch.from_numpy(mask[None]))
            return scores.argmax(1).item()

    def __call__(self, ep, est, targets, rule, hold):
        frames = ep.ctl.frames(est)
        cmd = np.zeros((ep.n, 3))
        for i in range(ep.n):
            if not est.active[i] or self.ctx['delivered'][i] or hold[i]:
                self.remaining[i] = 0
                if self.collect:
                    self.end_transition(i)  # The coordinator takes over this interval.
                continue
            pos, frame = est.pos[i], frames[i]
            guide, key = self.guide(i, int(targets[i]), est)
            if self.remaining[i] <= 0:
                if self.centerline is None:
                    length = min(.5, np.linalg.norm(guide))
                    moves = (DIRECTIONS @ frame) * length
                    obs_frame = frame
                else:
                    leg = self.legs[i][int(targets[i])]
                    k = self.key_index[i]
                    moves, obs_frame, radial = self.centerline.candidates(ep, est, i, self.graph, leg[k], leg[max(0, k-2)])
                    moves = moves[list(self.action_ids)]
                    guide = moves[0]
                edge = est.edge[i] if self.centerline is None else self.centerline.edges[i]
                mask = self.geometry_mask(pos, moves, edge)
                others = [j for j in range(ep.n) if j != i and est.active[j]
                          and (self.centerline is None or est.peers_vis[i, j])]
                peers = [(est.pos[j] - pos, est.vel[j] - est.vel[i]) for j in others]
                horizon = HORIZON_STEPS * ep.env.config.control_dt_s
                for j in others:
                    future = est.pos[j] + horizon * est.vel[j]
                    mask &= np.linalg.norm(pos + moves - future, axis=1) >= min(self.safe_distance, np.linalg.norm(pos - est.pos[j]))
                if self.centerline is not None:
                    # Clipping at a key point or a narrow cross-section may collapse several actions.
                    same = np.linalg.norm(moves[:, None] - moves[None, :], axis=2) < 1e-6
                    mask &= ~np.tril(same, -1).any(axis=1) & ~same[:, -1]
                mask[-1] = True  # Active hold reference can drift; shared safety layers stay active.
                peer, pv, has_peer = nearest(peers)
                obs, ov, has_obs = nearest(est.particles[i])
                clearance, _ = self.sdf(pos, edge)
                if self.adaptive_diagonals:
                    obstacles = [(r, v + est.vel[i]) for r, v in est.particles[i]]
                    peer_tracks = [(est.pos[j] - pos, est.vel[j]) for j in others]
                    risk = centerline_risk(clearance - self.body, moves[0], obstacles, peer_tracks,
                                           horizon, self.body, self.safe_distance)
                    self.adaptive_counts['decisions'] += 1
                    screened, decision = screen_diagonals(mask, risk)
                    if decision is not None:
                        self.adaptive_counts[decision] += 1
                    self.adaptive_counts['masked_options'] += int(mask.sum() - screened.sum())
                    mask = screened
                features = np.r_[obs_frame @ bounded(guide), obs_frame @ bounded(key), obs_frame @ est.vel[i],
                                 obs_frame @ bounded(peer / 5.), obs_frame @ pv, has_peer,
                                 obs_frame @ bounded(obs / 3.), obs_frame @ ov, has_obs, clearance - self.body].astype(np.float32)
                if self.centerline is not None:
                    features = np.r_[features, radial.astype(np.float32)]
                h = self.history[i]
                h.append(features)
                history = np.stack([h[0]] * (HISTORY - len(h)) + list(h))
                self.end_transition(i, history, mask)
                if self.rng.random() < self.epsilon:
                    act = self.rng.choice(np.flatnonzero(mask))
                elif self.policy is None:
                    if self.centerline is None:
                        act = np.argmax(np.where(mask, moves @ guide, -np.inf))
                    else:
                        act = self.choose_centerline_rule(i, est, moves, mask, others, horizon, clearance - self.body)
                else:
                    act = self.choose_policy_action(history, mask)
                self.choice_counts[act] += 1
                self.local_goal[i] = pos + moves[act]
                self.remaining[i] = HORIZON_STEPS
                if self.collect:
                    self.pending[i] = dict(history=history, mask=mask, action=act, reward=0., duration=0,
                                           start=ep.env.positions_mm[i].copy(), direction=guide / max(1e-8, np.linalg.norm(guide)))
            self.remaining[i] -= 1
            # Position servo in the simulator's normalised command units; physics integrates motion.
            cmd[i] = frame @ bounded(4. * (self.local_goal[i] - pos) - .15 * est.vel[i])
        return cmd

    def after_step(self, ep, out, info, ctx, newly_delivered):
        if not self.collect:
            return
        pos = ep.env.positions_mm[:ep.n]
        dt = float(info['step_duration_s'])
        near = clearance_costs(ep.env, ep.n, ctx['wall_clearance_mm']) if self.clearance_weight else None
        for i, p in enumerate(self.pending):
            if p is None:
                continue
            progress = (pos[i] - p['start']) @ p['direction']
            p['start'] = pos[i].copy()
            close = any(j != i and ep.env.active[j] and np.linalg.norm(pos[j] - pos[i]) < self.safe_distance for j in range(ep.n))
            contact = out['wall'][i] + info['particle_contact_s'][i]
            reward = (progress - .04 * dt - self.contact_weight * contact
                      - float(close) * dt + 6 * newly_delivered[i] - 8 * out['lost'][i])
            if near is not None:
                self.exposure_s += dt * near[:, i]
                reward -= self.clearance_weight * dt * near[:, i].sum()
            p['reward'] += .995 ** p['duration'] * reward
            p['duration'] += 1
            if newly_delivered[i] or out['lost'][i]:
                self.end_transition(i)

    def finish(self, summary):
        for i in range(len(self.pending)):
            self.end_transition(i)
        return self.transitions
