"""Paired rule-policy ablations, with decision-level exposure and alternative-goal distances."""
import argparse
from collections import defaultdict
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import ACTION_NAMES, centerline_risk
from marl.v3.waypoint_dqn import WaypointController
from scripts.v3.run_waypoint_pilot import BaseTask, DATA, METRICS, SceneBuilder, config_from, dataset, run_configuration

FULL = tuple(range(13))
CATALOGS = {
    'full13': FULL,
    'eleven': tuple(i for i in FULL if i not in (7, 11)),
    'cardinal9': (0, 1, 2, 3, 4, 6, 8, 10, 12),
    'seven': (0, 2, 4, 6, 8, 10, 12),
    'no_recenter': tuple(i for i in FULL if i != 3),
    'no_diag11': tuple(i for i in FULL if i != 11),
    'adaptive9_13': FULL,
}
EXTRA = ('obstacle_contact_robot_s', 'obstacle_collision_events', 'deadlock',
         'min_inter_cluster_distance_mm', 'min_wall_clearance_mm', 'wall_projection_rewrite_steps',
         'shield_intervention_steps', 'target_coverage')


class AuditController(WaypointController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exposures = defaultdict(lambda: np.zeros(13, int))
        self.alternatives = []
        self.only_hold = 0
        self.forks = np.flatnonzero(self.graph.degree >= 3)

    def choose_centerline_rule(self, i, est, moves, mask, others, horizon, clearance):
        act = super().choose_centerline_rule(i, est, moves, mask, others, horizon, clearance)
        self.exposures['feasible'] += mask
        self.exposures['all'][act] += 1
        self.only_hold += int(mask.sum() == 1)
        obstacles = [(r, v + est.vel[i]) for r, v in est.particles[i]]
        peers = [(est.pos[j] - est.pos[i], est.vel[j]) for j in others]
        wall, peer, obstacle = centerline_risk(clearance, moves[0], obstacles, peers, horizon, self.body, self.safe_distance)
        fork = len(self.forks) and self.graph.dist[self.centerline.stations[i], self.forks].min() <= 1.
        tags = {'wall': wall, 'peer': peer, 'obstacle': obstacle, 'fork': bool(fork),
                'risk': wall or peer or obstacle, 'advance_masked': not mask[0], 'hold_only': mask.sum() == 1}
        for tag, active in tags.items():
            if active:
                self.exposures[tag][act] += 1
        if act not in CATALOGS['seven']:
            # Compare the actual reference with its nearest retained feasible reference in this very state.
            distances = np.where(mask, np.linalg.norm(moves - moves[act], axis=1), np.inf)
            self.alternatives.append([act, bool(tags['risk']),
                                      *[float(distances[list(CATALOGS[c])].min()) for c in ('eleven', 'cardinal9', 'seven')]])
        return act


def episode(job):
    suite, row, catalog = job
    torch.set_num_threads(1)
    sb = SceneBuilder(BaseTask(**row['task']))
    try:
        cfg = config_from(row)
        assert sb.base_task_hash == row['base_task_hash'] and cfg.hash(sb.base_task_hash) == row['configuration_hash']
        controllers = []

        def make_controller(ep, ctx):
            klass = AuditController if catalog == 'full13' else WaypointController
            c = klass(ep, ctx, cfg, centerline=True, action_ids=CATALOGS[catalog],
                      adaptive_diagonals=catalog == 'adaptive9_13')
            controllers.append(c)
            return c

        s, _ = run_configuration(sb, cfg, local='centerline_rule', controller_factory=make_controller,
                                 coordination='proposed:swap_only', hold_mode='station')
        c = controllers[0]
        result = dict(suite=suite, task=sb.base_task_hash, configuration_hash=cfg.hash(sb.base_task_hash),
                      anatomy=sb.task.anatomy, n=cfg.n, catalog=catalog,
                      counts=dict(zip(c.action_ids, c.choice_counts.tolist())), **{k:s[k] for k in (*METRICS, *EXTRA)})
        if c.adaptive_diagonals:
            result['adaptive_counts'] = c.adaptive_counts
        if catalog == 'full13':
            result.update(exposures={k:v.tolist() for k,v in c.exposures.items()}, alternatives=c.alternatives)
        return result
    finally:
        sb.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--catalogs', nargs='+', choices=CATALOGS,
                    default=['full13', 'eleven', 'cardinal9', 'seven'])
    args = ap.parse_args()
    normal = dataset('validation')
    crossed = list(map(json.loads,(DATA.parent / 'COORDINATION_RESULTS/crossing_configs_validation.jsonl').read_text().splitlines()))
    assert len(normal) == len(crossed) == 45 and all(r['log']['found'] for r in crossed)
    assert {r['base_task_hash'] for r in normal} == {r['base_task_hash'] for r in crossed}
    groups = {'ordinary':normal, 'crossing':crossed}
    args.out.mkdir(parents=True, exist_ok=False)
    selected = {name: CATALOGS[name] for name in args.catalogs}
    protocol = dict(catalogs=selected, actions=ACTION_NAMES,
                    tasks={name:[(r['base_task_hash'], r['configuration_hash']) for r in rows] for name, rows in groups.items()},
                    risk='estimated wall clearance <0.2 mm; closest linear approach on standard advance over 0.5 s: peer <2 mm or obstacle <body radius + 0.18 mm',
                    adaptive='Mask only the four diagonal IDs outside the observed risk union, preserving the full mask if every surviving non-hold move would disappear.',
                    fork='within 1 mm graph distance of a junction; contextual, excluded from risk union',
                    alternatives='[original ID, risk, closest feasible distance in mm (11,9,7)] on full13 visits',
                    decision='Review paired safety regressions including newly unsafe successful tasks, new spacing conflicts, obstacle contacts, losses and deadlocks; report travel time and contact duration even when binary metrics agree.')
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    jobs = [(suite,row,catalog) for catalog in selected for suite,rows in groups.items() for row in rows]
    with mp.get_context('fork').Pool(args.workers) as pool, (args.out/'paired.jsonl').open('x') as stream:
        for r in pool.imap_unordered(episode,jobs):
            stream.write(json.dumps(r)+'\n')
            stream.flush()


if __name__=='__main__':
    main()
