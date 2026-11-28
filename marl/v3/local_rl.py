"""Local layer (Phase D): variable-size, interaction-aware candidate selection.

Each cluster runs the same actor on its own deployable observation and, every DECISION_STEPS control
steps, picks one of K candidate commands.  The chosen command still passes the shared execution layer
(TPG gate / station hold, wall SDF projection, spacing shield, command limit), so every comparison
with rule-based controllers uses the same safety layer.

Candidates (local frame t, n, b of the pursuit controller; K = 9)
  0 guarded pursuit (exactly the classical SettleGuard command)   1 pursuit x 0.6   2 pursuit x 0.3
  3 station hold (PI on the image estimate)                      4 retreat (-0.5 x pursuit)
  5/6 pursuit +/- 0.5 n                                           7/8 pursuit +/- 0.5 b
Candidate 0 makes the classical controller a member of the action set: a policy that always picks
it reproduces the pursuit arm exactly (tested).

Observation (nothing from simulator truth)
  self   [D_SELF]  estimated velocity and last command (local frame), map lumen radius and estimated
                   clearance at the estimated position, geodesic distance to the current target,
                   nominal map flow speed, released / delivered / TPG-hold flags, mission time,
                   online LS gain and drift (local frame) and its residual
  nbrs   [N_MAX-1, D_NB] masked set: relative position and velocity (local frame), distance,
                   neighbour hold flag, distance / d_safe
  cand   [K, D_CAND] candidate command, predicted displacement over the decision horizon (mu, local
                   frame) and its uncertainty sigma, predicted wall clearance, predicted minimum
                   neighbour distance (neighbours extrapolated at their estimated velocity), predicted
                   progress towards the target, predicted spacing risk
"""
from __future__ import annotations

import time

import numpy as np

N_MAX = 4
K = 9
DECISION_STEPS = 5
D_SELF = 22
D_NB = 9
D_CAND = 11
CAND_NAMES = ['pursuit', 'pursuit_0.6', 'pursuit_0.3', 'hold', 'retreat', '+n', '-n', '+b', '-b']


def candidates_local(guard_local):
    """[n, K, 3] candidate commands in the local frame from the guarded pursuit command."""
    g = np.asarray(guard_local, float)
    n = len(g)
    C = np.zeros((n, K, 3))
    C[:, 0] = g; C[:, 1] = .6 * g; C[:, 2] = .3 * g
    C[:, 3] = 0.                       # replaced by the station-keeping command in the controller
    C[:, 4] = -.5 * g
    for k, (axis, sgn) in enumerate([(1, 1), (1, -1), (2, 1), (2, -1)]):
        c = g.copy(); c[:, axis] += .5 * sgn
        nrm = np.linalg.norm(c, axis=1, keepdims=True)
        C[:, 5 + k] = np.where(nrm > 1, c / np.maximum(nrm, 1e-9), c)
    return C


class LSPredictor:
    """Online least squares per cluster: v_est(t) = g * u(t - 1) + d, window of 30 samples."""
    name = 'ls'

    def __init__(self, n, window=30):
        self.n, self.window = n, window
        self.U = [[] for _ in range(n)]; self.V = [[] for _ in range(n)]
        self.gain = np.ones(n); self.drift = np.zeros((n, 3)); self.resid = np.full(n, .3)

    def update(self, i, u_prev_world, v_est_world):
        self.U[i].append(np.asarray(u_prev_world, float)); self.V[i].append(np.asarray(v_est_world, float))
        self.U[i] = self.U[i][-self.window:]; self.V[i] = self.V[i][-self.window:]
        if len(self.U[i]) >= 8:
            U = np.asarray(self.U[i]); V = np.asarray(self.V[i])
            # v = g u + d (scalar g, vector d): linear in (g, d)
            A = np.zeros((3 * len(U), 4)); A[:, 0] = U.reshape(-1)
            for a in range(3):
                A[a::3, 1 + a] = 1.
            sol, *_ = np.linalg.lstsq(A + 1e-9, V.reshape(-1), rcond=None)
            self.gain[i] = float(np.clip(sol[0], .2, 2.)); self.drift[i] = np.clip(sol[1:], -1.5, 1.5)
            self.resid[i] = float(np.sqrt(np.mean((A @ np.r_[self.gain[i], self.drift[i]] - V.reshape(-1)) ** 2)))

    def predict(self, i, u_world, horizon, feats=None):
        """mu [K,3] world displacement over horizon, sigma [K]."""
        u = np.asarray(u_world, float)
        mu = horizon * (self.gain[i] * u + self.drift[i])
        sig = np.full(len(u), horizon * self.resid[i] / np.sqrt(max(len(self.U[i]), 1)) + horizon * .05)
        return mu, sig


class EnsemblePredictor:
    """Frozen action-conditioned ensemble: input = predictor features + candidate command (local),
    output = displacement over the decision horizon (local frame); sigma = member spread."""
    name = 'ensemble'

    def __init__(self, path):
        import torch
        blob = torch.load(path, map_location='cpu', weights_only=False)
        self.heads = blob.get('heads', 'mse')
        self.members = []
        for sd in blob['members']:
            net = make_predictor_net(blob['d_in'], 6 if self.heads == 'nll' else 3)
            net.load_state_dict(sd); net.eval(); self.members.append(net)
        self.x_mean, self.x_std = np.asarray(blob['x_mean']), np.asarray(blob['x_std'])
        self.y_scale = float(blob['y_scale'])
        self.torch = torch

    def predict_local(self, feats, cand_local):
        """feats [D_PRED_FEATS], cand_local [K,3] -> mu_local [K,3], sigma [K]."""
        X = np.concatenate([np.repeat(feats[None], len(cand_local), 0), cand_local], 1)
        X = (X - self.x_mean) / self.x_std
        with self.torch.no_grad():
            xt = self.torch.as_tensor(X, dtype=self.torch.float32)
            out = np.stack([m(xt).numpy() for m in self.members])
        if self.heads == 'nll':                       # mean plus a learned per-axis variance
            mu = out[..., :3] * self.y_scale
            var = np.exp(np.clip(out[..., 3:], -12., 6.)) * self.y_scale ** 2
            sig = np.sqrt(var.mean(0).sum(-1) + (mu.var(0).sum(-1)))
            return mu.mean(0), sig
        Y = out * self.y_scale
        return Y.mean(0), np.linalg.norm(Y.std(0), axis=1)


def make_predictor_net(d_in, out=3):
    """out = 3 for a mean-only member, 6 for mean plus log-variance (Gaussian NLL head)."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, out))


def predictor_features(selfvec):
    """Predictor input: the motion-relevant part of the self observation (local frame)."""
    return np.asarray(selfvec, float)[[0, 1, 2, 3, 4, 5, 6, 7, 9, 16, 17, 18, 19, 20, 21]]


D_PRED_FEATS = 15


class FeatureBuilder:
    """Deployable features for every cluster (estimates + preoperative map + executor context)."""

    def __init__(self, ep, ctx, predictor='ls', ensemble=None):
        from marl.v3.vessel_graph import VesselGraph
        from marl.vessel_sdf import VesselSDF
        self.ep, self.ctx = ep, ctx
        self.g = VesselGraph(ep.env)
        self.sdf = VesselSDF(ep.sensor)
        self.n = ep.n
        self.ls = LSPredictor(self.n)
        self.mode = predictor
        self.ens = ensemble
        self.prev_world = np.zeros((self.n, 3))
        self.horizon = DECISION_STEPS * float(ep.env.config.control_dt_s)
        self.body = float(ep.ctl.body)
        self.d_safe = float(ctx['d_safe'])
        self.targets = ep.env.clot_stations

    def observe_motion(self, est, sent_world):
        for i in range(self.n):
            if est.active[i]:
                self.ls.update(i, self.prev_world[i], est.vel[i])
        self.prev_world = np.asarray(sent_world, float).copy()

    def build(self, est, frames, cand_local):
        n = self.n; ctx = self.ctx
        S = np.zeros((n, D_SELF)); NB = np.zeros((n, N_MAX - 1, D_NB)); M = np.zeros((n, N_MAX - 1))
        C = np.zeros((n, K, D_CAND))
        cur = ctx['current']; delivered = ctx['delivered']; hold = ctx['hold']
        lumen = np.zeros(n); clear = np.zeros(n)
        for i in range(n):
            if not est.active[i]:
                continue
            F = frames[i]
            st = int(est.station[i])
            D, _ = self.sdf(est.pos[i], int(est.edge[i]))
            lumen[i] = float(self.g.radius[st]); clear[i] = float(D - self.body)
            tgt = int(self.targets[cur[i]])
            S[i, 0:3] = F @ est.vel[i]
            S[i, 3:6] = F @ self.prev_world[i]
            S[i, 6] = lumen[i]; S[i, 7] = clear[i]
            S[i, 8] = min(float(self.g.dist[st, tgt]), 200.) / 50.
            S[i, 9] = float(self.g.flow[st]) * 5.
            S[i, 10] = 1.; S[i, 11] = float(delivered[i]); S[i, 12] = float(hold[i])
            S[i, 13] = float(ctx['t']) / float(ctx['deadline'])
            S[i, 14] = sum(1. for j in range(n) if j != i and est.active[j]) / (N_MAX - 1)
            S[i, 15] = float(self.g.depth[tgt] > self.g.depth[st])
            S[i, 16] = self.ls.gain[i]; S[i, 17:20] = F @ self.ls.drift[i]; S[i, 20] = self.ls.resid[i]
            S[i, 21] = min(len(self.ls.U[i]), 30) / 30.
            k = 0
            for j in range(n):
                if j == i or not est.active[j] or k >= N_MAX - 1:
                    continue
                rel = est.pos[j] - est.pos[i]; d = float(np.linalg.norm(rel))
                NB[i, k, 0:3] = F @ rel / 5.; NB[i, k, 3:6] = F @ (est.vel[j] - est.vel[i])
                NB[i, k, 6] = min(d, 20.) / 5.; NB[i, k, 7] = float(hold[j]); NB[i, k, 8] = d / self.d_safe
                M[i, k] = 1.; k += 1
        for i in range(n):
            if not est.active[i]:
                continue
            F = frames[i]
            cl = cand_local[i]
            cw = np.stack([F.T @ c for c in cl])
            if self.mode == 'ensemble' and self.ens is not None:
                mu_l, sig = self.ens.predict_local(predictor_features(S[i]), cl)
                mu_w = np.stack([F.T @ m for m in mu_l])
            else:
                mu_w, sig = self.ls.predict(i, cw, self.horizon)
                mu_l = np.stack([F @ m for m in mu_w])
            route_dir = cw[0] / max(np.linalg.norm(cw[0]), 1e-9)
            for k_ in range(K):
                p = est.pos[i] + mu_w[k_]
                D, _ = self.sdf(p, int(est.edge[i]))
                dmin = 20.
                for j in range(n):
                    if j != i and est.active[j]:
                        dmin = min(dmin, float(np.linalg.norm(p - (est.pos[j] + self.horizon * est.vel[j]))))
                risk = max(0., 1. - dmin / (1.5 * self.d_safe)) ** 2
                C[i, k_, 0:3] = cl[k_]; C[i, k_, 3:6] = mu_l[k_]; C[i, k_, 6] = sig[k_]
                C[i, k_, 7] = float(D - self.body); C[i, k_, 8] = dmin / 5.
                C[i, k_, 9] = float(mu_w[k_] @ route_dir); C[i, k_, 10] = risk
        return dict(self_=S.astype(np.float32), nb=NB.astype(np.float32), nb_mask=M.astype(np.float32),
                    cand=C.astype(np.float32))


# ------------------------------------------------------------------- policy
ABLATIONS = ('full', 'no_prediction', 'no_sigma', 'no_neighbours', 'no_interaction_reward', 'no_history',
             'no_randomisation', 'fixed_size')


def make_policy(variant='full', hidden=64):
    import torch
    import torch.nn as nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.variant = variant
            h = hidden
            self.self_enc = nn.Sequential(nn.Linear(D_SELF, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            if variant == 'fixed_size':      # flat neighbour slots: order-dependent, width fixed at N_MAX - 1
                self.nb_enc = nn.Sequential(nn.Linear((N_MAX - 1) * (D_NB + 1), h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            else:                            # masked Deep Sets: permutation invariant, any neighbour count
                self.nb_enc = nn.Sequential(nn.Linear(D_NB, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            self.cand = nn.Sequential(nn.Linear(D_CAND + 2 * h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
            self.value = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, 1))

        def mask_inputs(self, s, nb, m, c):
            s, nb, m, c = s.clone(), nb.clone(), m.clone(), c.clone()
            if self.variant == 'no_prediction':
                c[..., 3:] = 0.
            if self.variant == 'no_sigma':
                c[..., 6] = 0.
            if self.variant == 'no_neighbours':
                nb[:] = 0.; m[:] = 0.; s[..., 14] = 0.; c[..., 8] = 0.; c[..., 10] = 0.
            if self.variant == 'no_history':
                s[..., 0:6] = 0.; s[..., 16:22] = 0.
            return s, nb, m, c

        def forward(self, s, nb, m, c):
            s, nb, m, c = self.mask_inputs(s, nb, m, c)
            zs = self.self_enc(s)
            if self.variant == 'fixed_size':
                zn = self.nb_enc(torch.cat([nb, m[..., None]], -1).flatten(-2))
            else:
                e = self.nb_enc(nb) * m[..., None]
                zn = e.sum(-2) / m.sum(-1, keepdim=True).clamp(min=1.)
            z = torch.cat([zs, zn], -1)
            zc = torch.cat([c, z[:, None, :].expand(-1, c.shape[1], -1)], -1)
            return self.cand(zc).squeeze(-1), self.value(z).squeeze(-1)

    return Policy()


# --------------------------------------------------------------- controller
REWARD = dict(progress=1.0, delivered=10., wall=2., obstacle_s=2., obstacle_event=5., lost=20., risk=1.0,
              violation=2., time=0.05, idle=0.02, team_success=20.)


class RLController:
    """Executor controller: candidate selection by a shared policy; records PPO transitions if asked."""

    def __init__(self, ep, ctx, policy, *, mode='sample', predictor='ls', ensemble=None, record=False,
                 reward=None, seed=0, interaction_reward=True):
        from scripts.benchmark_lysis import SettleGuard
        from marl.v3.coordination import StationKeeper
        import torch
        torch.set_num_threads(1)          # one simulator process = one core; oversubscription costs 10x
        self.ep, self.ctx, self.policy, self.mode = ep, ctx, policy, mode
        self.torch = torch
        self.guard = SettleGuard(ep)
        self.fb = FeatureBuilder(ep, ctx, predictor=predictor, ensemble=ensemble)
        self.keeper = StationKeeper(ep.n, float(ep.env.config.control_dt_s))
        self.n = ep.n; self.step = 0
        self.choice = np.zeros(self.n, int); self.rng = np.random.default_rng(seed)
        self.record = record; self.R = dict(REWARD, **(reward or {}))
        if not interaction_reward:
            self.R['risk'] = 0.; self.R['violation'] = 0.
        self.traj = [[] for _ in range(self.n)]; self.pending = [None] * self.n
        self.prev_d = None; self.choice_counts = np.zeros(K, int); self.decide_time = 0.

    def __call__(self, ep, est, targets, rule, hold):
        guard_local = np.asarray(self.guard(ep, est, targets, rule, hold), float)
        frames = ep.ctl.frames(est)
        self.fb.observe_motion(est, ep.sent_world)
        cand = candidates_local(guard_local)
        for i in range(self.n):
            cand[i, 3] = frames[i] @ self.keeper.command(i, est.pos[i]) if est.active[i] else 0.
        decide = self.step % DECISION_STEPS == 0
        self.step += 1
        live = est.active & ~np.asarray(self.ctx['delivered'], bool)
        if decide and live.any():
            t0 = time.monotonic()
            obs = self.fb.build(est, frames, cand)
            if self.mode == 'fixed0':
                acts = np.zeros(self.n, int); logp = np.zeros(self.n); val = np.zeros(self.n)
            else:
                T = self.torch
                with T.no_grad():
                    logits, v = self.policy(T.as_tensor(obs['self_']), T.as_tensor(obs['nb']),
                                            T.as_tensor(obs['nb_mask']), T.as_tensor(obs['cand']))
                    dist = T.distributions.Categorical(logits=logits)
                    a = dist.sample() if self.mode == 'sample' else logits.argmax(-1)
                    acts = a.numpy(); logp = dist.log_prob(a).numpy(); val = v.numpy()
            for i in range(self.n):
                if not live[i]:
                    continue
                if self.record:
                    if self.pending[i] is not None:
                        self.traj[i].append(self.pending[i])
                    self.pending[i] = dict(s=obs['self_'][i], nb=obs['nb'][i], m=obs['nb_mask'][i], c=obs['cand'][i],
                                           a=int(acts[i]), logp=float(logp[i]), v=float(val[i]), r=0., done=False)
                if self.choice[i] != 3 and acts[i] == 3:
                    self.keeper.release(i)
                self.choice[i] = int(acts[i]); self.choice_counts[acts[i]] += 1
            self.decide_time += time.monotonic() - t0
        out = np.zeros((self.n, 3))
        for i in range(self.n):
            if live[i]:
                out[i] = cand[i, self.choice[i]]
                if self.choice[i] != 3:
                    self.keeper.release(i)
            else:
                out[i] = guard_local[i]
        return out

    # reward bookkeeping (training only; uses simulator truth, never fed to the policy)
    def after_step(self, ep, out, info, ctx, newly_delivered):
        if not self.record:
            return
        env = ep.env; n = self.n; R = self.R; dt = float(info['step_duration_s'])
        g = self.fb.g; cur = ctx['current']
        d = np.array([g.dist[int(env.robot_stations[i]), int(env.clot_stations[cur[i]])] for i in range(n)])
        if self.prev_d is None:
            self.prev_d = d.copy()
        r = np.zeros(n)
        act = env.active[:n]
        r += R['progress'] * np.clip(self.prev_d - d, -.5, .5) * act
        r += R['delivered'] * newly_delivered
        r -= R['wall'] * np.asarray(out['wall'], float)
        r -= R['obstacle_s'] * np.asarray(info.get('particle_contact_s', np.zeros(n)), float)
        r -= R['obstacle_event'] * np.asarray(info.get('particle_collision_events', np.zeros(n)), float)
        r -= R['lost'] * np.asarray(out['lost'], float)
        P = env.positions_mm[:n]
        for a in range(n):
            for b in range(a + 1, n):
                if act[a] and act[b]:
                    dd = float(np.linalg.norm(P[a] - P[b]))
                    pen = R['risk'] * max(0., 1. - dd / (1.5 * self.fb.d_safe)) ** 2 * dt
                    if dd < self.fb.d_safe:
                        pen += R['violation'] * dt
                    r[a] -= pen; r[b] -= pen
        r -= R['time'] * dt * act
        for i in range(n):
            near = any(float(np.linalg.norm(P[i] - P[j])) < 3 * self.fb.d_safe for j in range(n) if j != i and act[j])
            if self.choice[i] in (2, 3, 4) and not near and not ctx['hold'][i]:
                r[i] -= R['idle']
        self.prev_d = np.where(newly_delivered > 0, np.nan, d)
        self.prev_d = np.where(np.isnan(self.prev_d), d, self.prev_d)
        for i in range(n):
            if self.pending[i] is not None:
                self.pending[i]['r'] += float(r[i])

    def finish(self, summary):
        if not self.record:
            return []
        bonus = self.R['team_success'] if summary['success'] else 0.
        out = []
        for i in range(self.n):
            if self.pending[i] is not None:
                self.pending[i]['r'] += bonus; self.pending[i]['done'] = True
                self.traj[i].append(self.pending[i]); self.pending[i] = None
            if self.traj[i]:
                self.traj[i][-1]['done'] = True
                out.append(self.traj[i])
        return out
