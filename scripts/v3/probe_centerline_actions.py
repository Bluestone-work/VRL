"""Apply each discrete reference for one control window from the same single-cluster dev state."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import ACTION_NAMES, section_frame
from marl.v3.waypoint_dqn import HORIZON_STEPS, WaypointController
from scripts.v3.run_waypoint_pilot import BaseTask, SceneBuilder, config_from, dataset, run_configuration


class ProbeDone(Exception):
    pass


def probe(job):
    row, action = job
    scene = SceneBuilder(BaseTask(**row['task']))
    config = config_from(row)
    if config.n != 1:
        raise ValueError('probe requires one cluster')
    result = dict(action=ACTION_NAMES[action], id=action, task=scene.base_task_hash)
    steps = decisions = 0
    before = frame = None

    def factory(ep, ctx):
        def choose(history, mask):
            nonlocal decisions, before
            decisions += 1
            valid = mask[0].numpy()
            choice = np.flatnonzero(valid)[0]
            if before is None and decisions >= 10 and valid.all():
                # Ground truth is recorded only for displacement scoring.
                before = ep.env.positions_mm[0].copy()
                result.update(t=ctx['t'], start_mm=before.tolist())
                choice = action
            elif before is not None:
                result['interrupted'] = True
                choice = action if valid[action] else choice
            scores = torch.zeros_like(mask, dtype=torch.float32)
            scores[0, choice] = 1.
            return scores

        controller = WaypointController(ep, ctx, config, policy=choose, centerline=True)

        def after_step(ep, out, info, ctx, newly):
            nonlocal steps, frame
            if before is None:
                return
            if steps == 0:
                graph = controller.graph
                a, b = ep.sensor.ends[controller.centerline.edges[0]]
                key = controller.legs[0][controller.target[0]][controller.key_index[0]]
                if graph.dist[a, key] < graph.dist[b, key]:
                    a, b = b, a
                frame = section_frame(graph.points[b] - graph.points[a], controller.centerline.normals[0])
                result['reference_mm'] = controller.local_goal[0].tolist()
            steps += 1
            if steps == HORIZON_STEPS or newly[0] or out['lost'][0]:
                delta = ep.env.positions_mm[0] - before
                result.update(steps=steps, displacement_snb_mm=(frame @ delta).tolist())
                ep.close()
                raise ProbeDone

        controller.after_step = after_step
        return controller

    try:
        run_configuration(scene, config, controller_factory=factory, coordination='proposed:swap_only',
                          hold_mode='station')
    except ProbeDone:
        return result
    finally:
        scene.close()
    raise ValueError('no decision with all actions feasible on this task')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    row = next(r for r in dataset('dev') if r['base_task_hash'] == args.task)
    with mp.get_context('fork').Pool(8) as pool:
        rows = pool.map(probe, [(row, a) for a in range(len(ACTION_NAMES))])
    assert all((r['t'], r['start_mm']) == (rows[0]['t'], rows[0]['start_mm']) for r in rows)
    with args.out.open('x') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
