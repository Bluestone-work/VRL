"""Temporal coordination at execution (Phase C).

All coordinators share the conflict zones of the release-aware temporal plan graph (TPG): for every
pair of planned routes, the arclength cells closer than d_safe + 0.6 mm.  They differ only in how the
passage order of each zone is chosen and revised.

  none      no gate (the spacing shield still acts)
  tpg       fixed order from the offline prioritised schedule (Hönig-style TPG), release-aware
  stpg      adapted switchable TPG (Jiang et al. AAAI 2025 / Berndt et al.): every 2 s the orders of
            zones neither cluster has entered are re-optimised on the nominal model, now with release
            offsets and parked clusters
  ccbs      adapted fixed-route CCBS (Andreychuk et al.): exhaustive continuous-time precedence search
            before execution, with release offsets as source times
  proposed  (1) progress- and uncertainty-aware switching: every 1 s the orders of unentered zones are
            re-optimised on a model that uses each cluster's *measured* progress rate (lower 80%
            bound over the last 5 s) instead of the nominal speed; a switch needs a predicted gain of
            at least 2 s (hysteresis) and must keep the predicted schedule deadlock-free;
            (2) in-corridor headway (`HeadwayGate`): a TPG can only stop a cluster *before* a zone, so
            two clusters that share a corridor from the release point on are never gated.  Within
            d_safe + 0.8 mm the follower (smaller depth from the root; for head-on pairs the
            later-released cluster) is held while its command points towards the other cluster and the
            pair distance is decreasing, for at most 5 s per pair (then 5 s of cooldown), and never
            behind a cluster that is itself held or parked after its last delivery

Holding.  A gate output says "do not enter".  hold_mode 'zero' sends a zero command (legacy: the
cluster drifts with the flow); 'station' keeps the cluster at the position where the hold started
with a PI controller on the image estimate (k_p = 2 /s, k_i = 1 /s^2, integral clamp 0.5 mm/s).
"""
from __future__ import annotations

import math

import numpy as np

from marl.v3.execute import release_aware_tpg


class _ReleaseAwareSTPG:
    def __init__(self, coord, release_s, period_s=2., measured=False, hysteresis_s=0., n_hist=50):
        from marl.lysis_baselines import SwitchableTPG
        self.base = SwitchableTPG(coord, period_s=period_s)
        self.c, self.release = coord, np.asarray(release_s, float)
        self.measured, self.hyst = measured, float(hysteresis_s)
        self.hist = [[] for _ in range(coord.n)]
        self.next_t = 0.; self.period = period_s
        self.switches = 0; self.solves = 0; self.predicted_deadlocks = 0

    def _speeds(self):
        out = np.full(self.c.n, self.c.speed)
        if not self.measured:
            return out
        for i, h in enumerate(self.hist):
            if len(h) >= 10:
                t0, s0 = h[0]; t1, s1 = h[-1]
                rates = [(b[1] - a[1]) / max(b[0] - a[0], 1e-6) for a, b in zip(h[::5], h[5::5])] or [(s1 - s0) / max(t1 - t0, 1e-6)]
                out[i] = float(np.clip(np.percentile(rates, 20), .05, self.c.speed * 1.5))
        return out

    def _simulate(self, order, prog, now, speeds, dt=.25, t_max=400.):
        c = self.c; n = c.n
        s = np.array(prog, float) * c.step; ends = np.array([len(p) - 1 for p in c.paths]) * c.step
        t, finish = 0., np.full(n, np.nan)
        while t < t_max:
            moved = False
            for i in range(n):
                if not np.isnan(finish[i]):
                    continue
                if s[i] >= ends[i] - 1e-9:
                    finish[i] = t; continue
                if now + t < self.release[i]:
                    moved = True; continue                     # still in the catheter
                blocked = False
                for zi, z in enumerate(c.zones):
                    if i not in (z['i'], z['j']):
                        continue
                    first = order.get(zi)
                    if first is None or first == i:
                        continue
                    a0 = (z['s0'] if z['i'] == i else z['u0']) * c.step
                    f1 = (z['s1'] if z['i'] == first else z['u1']) * c.step
                    if s[first] <= f1 and a0 - c.stop_margin - 1. <= s[i] < a0:
                        blocked = True; break
                if not blocked:
                    s[i] = min(s[i] + speeds[i] * dt, ends[i]); moved = True
            if np.all(~np.isnan(finish)):
                return float(finish.sum())
            if not moved:
                return math.inf
            t += dt
        return math.inf

    def update(self, t, active):
        c = self.c
        for i in range(c.n):
            if active[i]:
                self.hist[i].append((t, c.progress[i] * c.step)); self.hist[i] = self.hist[i][-50:]
        if t < self.next_t or not c.zones:
            return
        self.next_t = t + self.period
        prog = c.progress.copy()
        free = []
        for zi, z in enumerate(c.zones):
            ia = prog[z['i']] >= z['s0'] or prog[z['j']] >= z['u0']
            if not ia:
                free.append(zi)
        if not free:
            return
        free = free[:10]
        speeds = self._speeds()
        base = dict(c.order)
        best_cost = self._simulate(base, prog, t, speeds); best = base
        if not math.isfinite(best_cost):
            self.predicted_deadlocks += 1
        import itertools
        for flips in itertools.product((0, 1), repeat=len(free)):
            if not any(flips):
                continue
            o = dict(base)
            for zi, f in zip(free, flips):
                if f:
                    z = c.zones[zi]; o[zi] = z['j'] if base.get(zi) == z['i'] else z['i']
            cost = self._simulate(o, prog, t, speeds)
            self.solves += 1
            if cost < best_cost - self.hyst:
                best_cost, best = cost, o
        if best != c.order:
            self.switches += 1; c.order = best


class HeadwayGate:
    """Bounded in-corridor headway hold.

    A TPG can only stop a cluster *before* a conflict zone, so clusters that share a corridor from the
    release point on are never gated.  This gate holds the follower of a close pair, under four rules
    that the validation pilot fixed (`COORDINATION_RESULTS/REPORT.md`):

      engage/release  a pair engages when it is inside d_hold and either closing or already inside
                      d_min (= d_safe, in violation).  A pair that engaged *in violation* stays engaged
                      until the distance exceeds d_hold again (hysteresis='violation', the default);
                      an advisory engagement is re-judged every step.  Judging every pair every step
                      releases holds on image-estimate jitter and lets pairs drift into violation
                      (hysteresis=False, pilot v4); making every engagement sticky holds clusters in
                      corridors other clusters need (hysteresis=True, pilot v5)
      direction       the follower is held only while its own command points at the other cluster
      no chaining     a cluster that is itself held, or that has finished its tour and is parked in the
                      corridor, cannot block a third cluster
      bounded         an engagement lasts at most max_hold_s.  The default escape 'swap_then_exempt'
                      first gives the right of way to the held cluster; if the pair reaches the cap
                      again before it has separated past d_hold, holding is not working for this pair,
                      so it is left ungated for exempt_s and only the spacing shield acts.  Without a
                      bound the rule livelocks (a static yield order starves the same cluster for the
                      whole episode, pilot v1); with swapping alone the two clusters alternate holds
                      until the deadline in a narrow corridor (pilot v6: 47-276 caps in the four tasks
                      it lost).  escape 'swap' and 'exempt' keep the single mechanisms for ablation

    Yield order: for head-on pairs the later-released cluster yields, otherwise the cluster with the
    smaller depth from the root (the one behind in the corridor).
    """

    def __init__(self, env, release_s, d_hold, d_min=0., max_hold_s=5., cooldown_s=5., closing_eps=2e-3,
                 escape='swap_then_exempt', exempt_s=20., hysteresis='violation'):
        self.env, self.release, self.d_hold, self.d_min = env, np.asarray(release_s, float), float(d_hold), float(d_min)
        self.max_hold_s, self.cooldown_s, self.closing_eps = float(max_hold_s), float(cooldown_s), float(closing_eps)
        self.exempt_s = float(exempt_s)
        self.escape, self.hysteresis = escape, bool(hysteresis)
        self.prev_d, self.engaged, self.exempt_until, self.swaps = {}, {}, {}, {}
        self.caps = {}                       # caps reached since the pair last separated past d_hold
        self.holds = self.timeouts = self.chained = self.holds_in_violation = self.given_up = 0

    def extra_hold(self, est, frames, local_cmd, depth_of, t=0., can_block=None):
        n = len(est.pos)
        world = np.stack([frames[i].T @ local_cmd[i] for i in range(n)])
        cand = {}
        for a in range(n):
            for b in range(n):
                if a == b or not (est.active[a] and est.active[b]):
                    continue
                key = (a, b)
                rel = est.pos[b] - est.pos[a]
                d = float(np.linalg.norm(rel))
                d_prev = self.prev_d.get(key)
                self.prev_d[key] = d
                if d >= self.d_hold or d < 1e-9 or (can_block is not None and not can_block[b]):
                    self.engaged.pop(key, None)
                    if d >= self.d_hold:
                        self.caps.pop((min(a, b), max(a, b)), None)      # separated: start over
                    continue
                closing = d_prev is not None and d <= d_prev - self.closing_eps
                sticky = key in self.engaged and (self.hysteresis is True or
                                                  (self.hysteresis == 'violation' and self.engaged[key][1]))
                if not sticky:
                    if not (d < self.d_min or closing):
                        self.engaged.pop(key, None); continue
                    if key not in self.engaged:
                        if t < self.exempt_until.get(key, -math.inf):
                            continue
                        self.engaged[key] = (t, d < self.d_min)
                if t - self.engaged[key][0] >= self.max_hold_s:         # bounded engagement
                    pair = (min(a, b), max(a, b))
                    self.caps[pair] = self.caps.get(pair, 0) + 1
                    give_up = self.escape == 'exempt' or (self.escape == 'swap_then_exempt' and self.caps[pair] > 1)
                    if give_up:
                        self.exempt_until[a, b] = self.exempt_until[b, a] = t + (
                            self.exempt_s if self.escape == 'swap_then_exempt' else self.cooldown_s)
                        self.caps[pair] = 0; self.given_up += 1
                    else:
                        self.swaps[pair] = self.swaps.get(pair, 0) + 1
                    self.engaged.pop(key, None); self.timeouts += 1; continue
                if float(world[a] @ rel) <= 0:                          # a is not driving at b
                    continue
                towards_b = float(world[b] @ -rel) > 0
                if towards_b:                                           # head-on: the later release yields
                    follower = a if self.release[a] > self.release[b] or (self.release[a] == self.release[b] and a > b) else b
                else:                                                   # following: the shallower cluster yields
                    follower = a if depth_of(a) <= depth_of(b) else b
                if self.swaps.get((min(a, b), max(a, b)), 0) % 2:       # right of way changed hands
                    follower = b if follower == a else a
                if follower != a:
                    continue
                cand[a] = b
                if d < self.d_min:
                    self.holds_in_violation += 1
        hold = np.zeros(n, bool)
        for a, b in cand.items():
            if b in cand:
                self.chained += 1; continue
            hold[a] = True
        self.holds += int(hold.sum())
        return hold


class _ReleaseAwareCCBS:
    """CCBS adapter whose event graph starts every cluster at its release time (source event times)."""
    def __init__(self, coord, release_s, deadline_s):
        from collections import deque
        from marl.ccbs_adapter import CCBSPlanner
        rel = np.asarray(release_s, float)

        class Planner(CCBSPlanner):
            def _schedule_cost(self_, order, nominal):
                c = self_.c
                events = [{0, len(p) - 1} for p in c.paths]
                edges = []
                for z, first in zip(c.zones, order):
                    i, j = z['i'], z['j']
                    exit_index, entry_index = z['s1'] + 1, z['u0']
                    if first == j:
                        i, j = j, i
                        exit_index, entry_index = z['u1'] + 1, z['s0']
                    if exit_index >= len(c.paths[i]) or entry_index == 0:
                        return math.inf
                    events[i].add(exit_index); events[j].add(entry_index)
                    edges.append(((i, exit_index), (j, entry_index), 0.))
                for i, idx in enumerate(events):
                    seq = sorted(idx)
                    for a_, b_ in zip(seq, seq[1:]):
                        edges.append(((i, a_), (i, b_), nominal[i][b_] - nominal[i][a_]))
                incoming = {(i, k): 0 for i, pts in enumerate(events) for k in pts}
                outgoing = {k: [] for k in incoming}
                times = {k: (rel[k[0]] if k[1] == 0 else 0.) for k in incoming}
                for a_, b_, dt in edges:
                    outgoing[a_].append((b_, dt)); incoming[b_] += 1
                queue = deque(k for k, cnt in incoming.items() if cnt == 0)
                visited = 0
                while queue:
                    a_ = queue.popleft(); visited += 1
                    for b_, dt in outgoing[a_]:
                        times[b_] = max(times[b_], times[a_] + dt)
                        incoming[b_] -= 1
                        if incoming[b_] == 0:
                            queue.append(b_)
                if visited != len(times):
                    return math.inf
                ends = [times[i, len(p) - 1] for i, p in enumerate(c.paths)]
                return sum(ends) if max(ends) <= self_.deadline_s else math.inf

        base = dict(coord.order)
        self.planner = Planner(coord, deadline_s=deadline_s).plan()
        self.c = coord
        self.fallback_to_tpg = not self.planner.has_plan
        if self.fallback_to_tpg:                 # no feasible precedence found: keep the TPG order
            coord.order = base
        self.switches = 0; self.solves = self.planner.nodes_expanded
        self.predicted_deadlocks = int(not self.planner.has_plan)

    def update(self, t, active):
        return


def build(kind, env, tours, station_path, d_safe, release_s, deadline_s):
    if kind == 'proposed_no_headway':
        coord = release_aware_tpg(env, tours, station_path, d_safe, release_s) if env.num_robots > 1 else None
        if coord is None:
            return None, None
        return coord, _ReleaseAwareSTPG(coord, release_s, period_s=1., measured=True, hysteresis_s=2.)
    if kind == 'none' or env.num_robots < 2:
        return None, None
    coord = release_aware_tpg(env, tours, station_path, d_safe, release_s)
    if kind == 'tpg':
        return coord, None
    if kind == 'stpg':
        return coord, _ReleaseAwareSTPG(coord, release_s, period_s=2., measured=False, hysteresis_s=0.)
    if kind.split(':')[0] == 'proposed':
        # 'proposed' is the design frozen after the validation pilot; 'proposed:flag,flag' turns single
        # elements off so every pilot iteration stays reproducible (COORDINATION_RESULTS/REPORT.md):
        #   one_band  no in-violation band (hold only while closing)
        #   instant   no engage/release hysteresis at all (judge the closing rate every step)
        #   sticky    every engagement is held until the pair separates, not only an in-violation one
        #   exempt    a bounded engagement always ends by leaving the pair ungated (never swaps)
        #   swap_only a bounded engagement always ends by swapping the order (never gives up)
        #   unbounded no cap on an engagement (the pilot v1 rule)
        flags = set(filter(None, kind.split(':')[1].split(','))) if ':' in kind else set()
        unknown = flags - {'one_band', 'instant', 'sticky', 'exempt', 'swap_only', 'unbounded'}
        if unknown:
            raise ValueError(f'unknown headway flags: {sorted(unknown)}')
        sched = _ReleaseAwareSTPG(coord, release_s, period_s=1., measured=True, hysteresis_s=2.)
        sched.headway = HeadwayGate(env, release_s, d_safe + 0.8,
                                    d_min=0. if 'one_band' in flags else d_safe,
                                    max_hold_s=math.inf if 'unbounded' in flags else 5.,
                                    escape='exempt' if 'exempt' in flags else ('swap' if 'swap_only' in flags else 'swap_then_exempt'),
                                    hysteresis=False if 'instant' in flags else (True if 'sticky' in flags else 'violation'))
        return coord, sched
    if kind == 'ccbs':
        return coord, _ReleaseAwareCCBS(coord, release_s, deadline_s)
    raise ValueError(kind)


def predicted_acyclic(coord, release_s):
    """True if the offline order admits a deadlock-free nominal execution."""
    if coord is None or not coord.zones:
        return True
    s = _ReleaseAwareSTPG(coord, release_s)
    return math.isfinite(s._simulate(dict(coord.order), np.zeros(coord.n, int), 0., np.full(coord.n, coord.speed)))


class StationKeeper:
    """PI position hold on the image estimate; returns world-frame commands for held clusters."""
    def __init__(self, n, dt, kp=2., ki=1., i_max=.5):
        self.n, self.dt, self.kp, self.ki, self.i_max = n, dt, kp, ki, i_max
        self.anchor = np.full((n, 3), np.nan); self.integ = np.zeros((n, 3))

    def command(self, i, pos):
        if not np.isfinite(self.anchor[i]).all():
            self.anchor[i] = pos; self.integ[i] = 0.
        e = self.anchor[i] - pos
        self.integ[i] = np.clip(self.integ[i] + self.ki * e * self.dt, -self.i_max, self.i_max)
        u = self.kp * e + self.integ[i]
        nrm = np.linalg.norm(u)
        return u / nrm if nrm > 1. else u

    def release(self, i):
        self.anchor[i] = np.nan; self.integ[i] = 0.
