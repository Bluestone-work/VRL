"""Five-second, paired particle encounters using the frozen 12-action policies."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import NAVIGATION_ACTION_IDS
from marl.v3.waypoint_dqn import WaypointController, WaypointQ
from scripts.v3.run_waypoint_pilot import BaseTask, SceneBuilder, config_from, run_configuration


class EndProbe(Exception):
    pass


def encounter(job, *, controller_factory=None, checkpoint=None, epoch=4):
    row, design, seed, layout, out = job
    torch.set_num_threads(1)
    scene = SceneBuilder(BaseTask(**row['task']))
    try:
        assert scene.base_task_hash == row['base_task_hash']
        cfg = config_from(row)
        focal = cfg.release_order[0]
        first_release = cfg.release_times[focal]
        cfg.release_times = [None if t is None else t - first_release for t in cfg.release_times]
        start = scene.geometry[cfg.release_stations[focal]]
        if layout == 'near':
            pts = scene.geometry[cfg.routes[focal]]
            assert np.linalg.norm(start - pts[0]) < 1.e-6
            lens = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            centre_distance = scene.probe.body_radius[0] + scene.probe.body_radius[1] + .07
            assert lens[-1] >= centre_distance
            scene.particles[0] = [np.interp(centre_distance, lens, axis) for axis in pts.T]
            gap = np.linalg.norm(start - scene.particles[0]) - sum(scene.probe.body_radius[:2])
            assert 0 < gap <= .071
        positions = scene.particles.tolist()
        scenario_id = hashlib.sha256(json.dumps([scene.base_task_hash, cfg.release_times, positions]).encode()).hexdigest()
        policy = None
        if controller_factory is None and design != 'rule':
            path = checkpoint if checkpoint is not None else out / f'{design}_{seed}.pt'
            ck = torch.load(path, map_location='cpu', weights_only=True)
            assert ck['seed'] == seed and ck['epoch'] == epoch and tuple(ck['action_ids']) == NAVIGATION_ACTION_IDS
            policy = WaypointQ(centerline=True, action_ids=NAVIGATION_ACTION_IDS)
            policy.load_state_dict(ck['state_dict'])
            policy.eval()
        result = dict(base=row['base_task_hash'], anatomy=row['task']['anatomy'], design=design, seed=seed,
                      layout=layout, scenario_id=scenario_id, focal=focal, initial_particle0_mm=positions[0],
                      initial_gap_mm=float(np.linalg.norm(start-scene.particles[0])-sum(scene.probe.body_radius[:2])),
                      seconds=0., events=0, particle_contact_s=0., wall_contact_s=0.)

        def factory(ep, ctx):
            if controller_factory is None:
                ctl = WaypointController(ep, ctx, cfg, centerline=True, action_ids=NAVIGATION_ACTION_IDS, policy=policy)
            else:
                ctl = controller_factory(ep, ctx)

            def after_step(ep, outcome, info, ctx, newly):
                result['seconds'] += float(info['step_duration_s'])
                result['events'] += int(info['particle_collision_events'][focal])
                result['particle_contact_s'] += float(info['particle_contact_s'][focal])
                result['wall_contact_s'] += float(outcome['wall'][focal])
                result['displacement_mm'] = float(np.linalg.norm(ep.env.positions_mm[focal] - start))
                result['lost'] = bool(outcome['lost'][focal])
                if result['seconds'] >= 5.-1.e-8 or newly[focal] or result['lost']:
                    ep.close()
                    raise EndProbe
            ctl.after_step = after_step
            return ctl

        try:
            run_configuration(scene, cfg, controller_factory=factory, coordination='proposed:swap_only', hold_mode='station')
        except EndProbe:
            pass
        return result
    finally:
        scene.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True, help='completed reward comparison directory')
    args = ap.parse_args()
    out = args.out
    torch.set_num_threads(1)
    with (out/'scenarios.json').open() as f:
        rows = [r for r in json.load(f)['test'] if r['suite']=='ordinary']
    protocol = json.loads((out/'protocol.json').read_text())
    keys = [(d, s) for d in protocol['reward_weights_contact_warning'] for s in protocol['seeds']] + [('rule', 0)]
    jobs = [(row, d, s, layout, out) for row in rows for d, s in keys for layout in ('original', 'near')]
    with mp.get_context('fork').Pool(8) as pool, (out/'particle_probe.jsonl').open('x') as f:
        for r in pool.imap(encounter, jobs):
            f.write(json.dumps(r)+'\n')
            f.flush()


if __name__=='__main__':
    main()
