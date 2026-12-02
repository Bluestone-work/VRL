"""Replay matched classical controllers and compare unrounded commands and positions."""
from collections import Counter
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.lysis_baselines import PacNMPC
from scripts.benchmark_lysis import SettleGuard, AdaptiveSettleGuard, WallGuard
from scripts.v3.long_centerline_dqn import LONG, SHORT
from scripts.v3.run_waypoint_pilot import BaseTask, SceneBuilder, config_from, run_configuration

TOL = 1e-10
METHODS = {'pursuit': SettleGuard, 'adaptive_pursuit': AdaptiveSettleGuard, 'pac_nmpc': PacNMPC}


class Capture:
    def __init__(self, ep, ctx, method):
        self.ctl = METHODS[method](ep)
        self.ctx = ctx
        self.raw, self.sent, self.positions, self.eligible = [], [], [], []
        self.counts = Counter()
        self.common = None

    def __call__(self, ep, est, tgt, rule, hold):
        eligible = est.active & ~self.ctx['delivered'] & ~hold
        self.eligible.append(eligible.copy())
        adaptive = isinstance(self.ctl, AdaptiveSettleGuard)
        if adaptive:
            old_release = self.ctl.release_until.copy()
        cmd = self.ctl(ep, est, tgt, rule, hold)
        self.raw.append(cmd.copy())
        self.counts['eligible'] += int(eligible.sum())
        if isinstance(self.ctl, WallGuard):
            dist = np.linalg.norm(ep.env.clot_positions_mm[tgt] - est.pos, axis=1)
            radius = self.ctl.radius * np.clip(self.ctl.resp, .5, 1.5) if adaptive else self.ctl.radius
            inside = eligible & (dist < radius)
            self.counts['inside_radius'] += int(inside.sum())
            self.counts['inside_with_common_motion'] += int((inside & (np.linalg.norm(self.common, axis=1) > TOL)).sum())
            changed = np.linalg.norm(cmd-self.common, axis=1) > TOL
            self.counts['scaled_eligible'] += int((eligible & changed).sum())
            self.counts['scaled_any'] += int(changed.sum())
            if adaptive:
                self.counts['stall_release_eligible'] += int((eligible & (self.ctl.release_until > old_release)).sum())
        else:
            self.counts['pac_diff_nominal_eligible'] += int((eligible & (np.linalg.norm(cmd-rule, axis=1)>TOL)).sum())
        return cmd

    def after_step(self, ep, outcome, info, ctx, newly):
        self.sent.append(ep.sent_world.copy())
        self.positions.append(ep.env.positions_mm[:ep.n].copy())


def replay(row, method, historical):
    scene = SceneBuilder(BaseTask(**row['task']))
    captured = []
    def factory(ep, ctx):
        c = Capture(ep, ctx, method)
        captured.append(c)
        return c

    original = WallGuard.__call__
    def capture_common(self, *args):
        output = original(self, *args)
        captured[0].common = output.copy()
        return output

    try:
        config = config_from(row)
        assert scene.base_task_hash == row['base_task_hash'] and config.hash(scene.base_task_hash) == historical['configuration_hash']
        with (patch.object(WallGuard,'__call__',capture_common) if method!='pac_nmpc' else nullcontext()):
            summary, _ = run_configuration(scene,config,controller_factory=factory,coordination='proposed:swap_only',hold_mode='station')
        assert all(summary[k] == historical[k] for k in historical.keys() & summary.keys())
        c = captured[0]
        if method == 'pac_nmpc':
            c.counts['optimizations'] = c.ctl.calls
        return {k:np.asarray(getattr(c,k)) for k in ('raw','sent','positions','eligible')}, dict(c.counts)
    finally:
        scene.close()


def audit(job):
    row, historical = job
    result = dict(task=row['base_task_hash'], anatomy=row['task']['anatomy'], suite=row['suite'])
    reference, counts = replay(row,'pursuit',historical['pursuit'])
    result['pursuit'] = counts
    for m in ('adaptive_pursuit','pac_nmpc'):
        trace, stats = replay(row,m,historical[m])
        n = min(len(trace['raw']), len(reference['raw']))
        stats['same_length'] = len(trace['raw']) == len(reference['raw'])
        for k in ('raw','sent','positions'):
            delta = np.linalg.norm(trace[k][:n]-reference[k][:n], axis=2)
            stats[k+'_different'] = int((delta>TOL).sum())
            stats[k+'_max_delta'] = float(delta.max())
            stats[k+'_exact_equal'] = bool(np.array_equal(trace[k],reference[k]))
        result[m] = stats
    return result


def main():
    test = json.loads((SHORT/'scenarios.json').read_text())['test']
    archive = list(map(json.loads,(LONG/'baselines.jsonl').read_text().splitlines()))
    by_task = {(r['task'],r['method']):r for r in archive}
    jobs = [(r,{m:by_task[r['base_task_hash'],m] for m in METHODS}) for r in test]
    with mp.get_context('fork').Pool(16) as pool, (LONG/'pursuit_trace_audit.jsonl').open('x') as out:
        for result in pool.imap_unordered(audit,jobs):
            out.write(json.dumps(result)+'\n')
            out.flush()


if __name__=='__main__':
    main()
