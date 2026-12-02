"""Observe normal-flow pilot replays without changing decisions or physics."""
import json
import multiprocessing as mp
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))
from environments.mca_physical_env import MCAPhysicalEnv
from marl.image_sensing import ImageSensor
from marl.v3.metrics import FourMetricRecorder
from scripts.v3.run_waypoint_pilot import dataset, rollout


def run(job):
    distance_fn = MCAPhysicalEnv._target_distances
    arrival_fn = FourMetricRecorder.mark_arrival
    observe_fn = ImageSensor.observe
    env = None
    arrival_errors = []
    position_errors = []

    def distances(instance, *args, **kwargs):
        nonlocal env
        env = instance
        return distance_fn(instance, *args, **kwargs)

    def arrival(rec, target, time):
        owner = rec.owner[target]
        error = env.positions_mm[owner] - env.clot_positions_mm[target]
        arrival_errors.append(float(np.linalg.norm(error)))
        return arrival_fn(rec, target, time)

    def observe(sensor):
        est = observe_fn(sensor)
        error = est.pos - sensor.env.positions_mm[:len(est.pos)]
        position_errors.extend(np.linalg.norm(error[est.active], axis=1))
        return est

    with patch.object(MCAPhysicalEnv, '_target_distances', distances), patch.object(FourMetricRecorder, 'mark_arrival', arrival), patch.object(ImageSensor, 'observe', observe):
        row, _ = rollout(job)
    assert position_errors
    err = np.asarray(position_errors)
    return dict(task=row['task'], arm=row['arm'], configuration_hash=row['configuration_hash'],
                success=row['success'], safe_success=row['safe_success'], T_last_deadline_scored_s=row['T_last_deadline_scored_s'],
                active_cluster_frames=len(err), over_030mm=int((err > .30).sum()),
                median_error_mm=float(np.median(err)), p95_error_mm=float(np.quantile(err,.95)),
                euclidean_at_recorded_arrivals_mm=arrival_errors)


if __name__ == '__main__':
    torch.set_num_threads(1)
    protocol=json.loads((OUT / 'protocol.json').read_text())
    val={r['base_task_hash']:r for r in dataset('validation')}
    weights=torch.load(OUT / 'policy.pt',map_location='cpu',weights_only=True)
    jobs=[(val[h],arm,weights if arm=='dqn' else None,0.,protocol['seed'])
          for h in protocol['validation'] for arm in ('dqn','pursuit')]
    with (OUT / 'validation_sensing_audit.jsonl').open('x') as f, mp.get_context('fork').Pool(10) as pool:
        for row in pool.imap_unordered(run,jobs):
            f.write(json.dumps(row)+'\n')
            f.flush()
