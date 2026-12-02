"""Replay the saved policies with only the transport blood velocity set to zero."""
import json
import multiprocessing as mp
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))
from environments.mca_physical_dynamics import PhysicalTubeTransport
from scripts.v3.run_waypoint_pilot import dataset, rollout


def run(job):
    calls = 0
    def still_fluid(transport, positions, edge, solution):
        nonlocal calls
        calls += 1
        return np.zeros_like(positions)

    with patch.object(PhysicalTubeTransport, 'velocity_mm_s', still_fluid):
        record, _ = rollout(job)
    if not calls:
        raise RuntimeError('transport override never reached')
    return dict(record, advection=False, calls=calls)


if __name__ == '__main__':
    torch.set_num_threads(1)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    val = {r['base_task_hash']:r for r in dataset('validation')}
    weights = torch.load(OUT / 'policy.pt',map_location='cpu',weights_only=True)
    jobs = [(val[h], arm, weights if arm == 'dqn' else None, 0., protocol['seed'])
            for h in protocol['validation'] for arm in ('dqn','pursuit','waypoint')]
    with (OUT / 'validation_no_advection.jsonl').open('x') as f, mp.get_context('fork').Pool(12) as pool:
        for row in pool.imap_unordered(run, jobs):
            f.write(json.dumps(row) + '\n')
            f.flush()
