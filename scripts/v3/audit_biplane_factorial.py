"""Paired fork traversal diagnostics, computed offline on frozen direct DQN policies."""
import argparse
import csv
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_biplane_forks as train

exp = train.exp
ROOT = train.OUT.parent
OUT = ROOT / 'direct_factorial'
ARMS = exp.DIRECT_ARMS


class JunctionAudit:
    def __init__(self, graph, route, robot):
        self.graph = graph
        self.robot = robot
        self.nodes = []
        self.states = []
        self.sectors = []
        self.targets = []
        for k, node in enumerate(route[1:-1], 1):
            if graph.degree[node] < 3:
                continue
            self.nodes.append(node)
            self.states.append('unseen')
            # Label each connected component on the tree after removing this fork.
            sector = np.zeros(graph.n, dtype=np.int8)
            for adjacent, _ in graph.env.tree.station_graph[node]:
                value = 1 if adjacent == route[k-1] else 2 if adjacent == route[k+1] else 3
                stack = [(adjacent, node)]
                while stack:
                    current, parent = stack.pop()
                    sector[current] = value
                    stack.extend((other, current) for other, _ in graph.env.tree.station_graph[current]
                                 if other != parent)
            self.sectors.append(sector)
            distance = .45
            target = graph.points[route[-1]]
            for a, b in zip(route[k:], route[k+1:]):
                step = graph.points[b] - graph.points[a]
                length = np.linalg.norm(step)
                if length >= distance:
                    target = graph.points[a] + distance / length * step
                    break
                distance -= length
            self.targets.append(target)
        self.current_fork = None
        self.wall_phase = ''
        self.counts = Counter()
        self.last_hold = False

    def physics(self, env, info, geo, velocity):
        i = self.robot
        if not self.nodes:
            if info['wall_contact_s'][i] > 0:
                self.wall_phase = 'no_fork'
            return
        edge = env.edges[i]
        a, b = env.transport.ends[edge]
        length = env.transport.length[edge]
        pos = env.positions_mm[i]
        along = np.clip(np.dot(pos-env.transport.points[a], env.transport.direction[edge]), 0., length)
        distances = np.minimum(along + self.graph.dist[a, self.nodes],
                               length-along + self.graph.dist[b, self.nodes])
        nearest = int(distances.argmin())
        self.current_fork = nearest if distances[nearest] <= .75 else None
        for j, distance in enumerate(distances):
            if self.states[j] == 'unseen' and distance <= .75:
                self.states[j] = 'entered'
            if self.states[j] == 'entered' and distance >= .30:
                side = self.sectors[j][a] or self.sectors[j][b]
                if side in (2, 3):
                    self.states[j] = 'correct' if side == 2 else 'wrong'
        if info['wall_contact_s'][i] > 0:
            self.wall_phase = self.states[nearest]

    def view(self, view, pos):
        self.masks = view.local_masks(pos)

    def candidates(self, i, moves, goal, pos):
        self.moves = moves
        self.pos = pos

    def decision(self, time, i, features, action, stage):
        if self.current_fork is not None and action == 11 and self.last_hold:
            self.counts['repeat_hold_near'] += 1
            aim = self.targets[self.current_fork] - self.pos
            lengths = np.linalg.norm(self.moves, axis=1)
            projection = self.moves @ aim
            aligned = (lengths > .05) & (projection > lengths*np.linalg.norm(aim)*np.cos(np.deg2rad(35)))
            samples = self.moves[:, None, :] * np.linspace(.125, 1., 8)[None, :, None]
            for mask, axes in zip(self.masks, ((0, 1), (0, 2))):
                pixels = np.rint(40 + samples[:, :, axes]/.04).astype(int)
                aligned &= mask[pixels[:,:,1], pixels[:,:,0]].all(axis=1)
            self.counts['repeat_hold_aligned'] += int(aligned.any())
        self.last_hold = action == 11


def audit_route(job):
    arm, model, ref = job
    index = ref['index']
    row, team, flow = exp.nav.random_route(index, 'test')
    i = int(team[-1])
    scene, graph = exp.nav.scene_graph(json.dumps(row['task'], sort_keys=True))
    audit = JunctionAudit(graph, row['paths'][i], i)
    sensor = exp.NextStageInputs() if arm in exp.LOOKAHEAD_ARMS else exp.DirectWaypointInputs()
    result, _, _ = exp.nav.episode(
        row, flow, team, 'dqn', 12, exp.load_net(arm, model), exp.nav.SEED+index,
        first_contact_ends=True, visual_features=sensor, active_speed_mm_s=1.5, image_guidance='forks',
        candidate_transform=exp.image_guided_moves if arm in exp.IMAGE_ARMS else None,
        on_wall_view=audit.view, on_candidates=audit.candidates, on_decision=audit.decision,
        on_physics=audit.physics)
    assert result['ending'] == ref['ending'] and result['action_counts'][i] == ref['action_counts']
    assert (result['wall_s'] > 0) == bool(audit.wall_phase) == ref['wall']
    states = Counter(audit.states)
    return dict(index=index, forks=len(audit.nodes), entered=len(audit.nodes)-states['unseen'],
                correct=states['correct'], wrong=states['wrong'], unresolved=states['entered'],
                wall_phase=audit.wall_phase, repeat_hold_near=audit.counts['repeat_hold_near'],
                repeat_hold_aligned=audit.counts['repeat_hold_aligned'])


def replay(arm, workers):
    folder = ROOT / ('forks_dqn_'+arm)
    epoch = json.loads((folder/'selection.json').read_text())['episodes']
    model = str(folder/f'{arm}_forks_{epoch}.pt')
    rows = json.loads((folder/'confirm.json').read_text())
    test = json.loads((exp.OUT/'panels.json').read_text())['confirm']
    assert len(test) == len(rows) == 768
    assert all(all(r[k] == v for k,v in case.items()) for r,case in zip(rows,test))
    jobs = [(arm,model,row) for row in rows]
    torch.set_num_threads(1)
    with get_context('fork').Pool(workers) as pool:
        metrics = list(pool.imap(audit_route, jobs))
    exp.table(OUT/(arm+'_forks.csv'), metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    replay(args.arm, args.workers)
