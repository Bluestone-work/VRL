"""Phase D gates for the local RL layer (`marl/v3/local_rl.py`).

D1  one policy runs on any cluster count N <= N_MAX (masked neighbour set, no architecture change).
D2  a policy that always picks candidate 0 reproduces the pursuit arm exactly: the classical
    controller is a member of the action set, so every later comparison shares one safety layer.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from marl.v3.execute import run_configuration
from marl.v3.local_rl import D_CAND, D_NB, D_SELF, K, N_MAX, RLController, candidates_local, make_policy
from marl.v3.scene import BaseTask, SceneBuilder
from scripts.make_nmi_figures_v3 import config_from

RUNS = Path('research/NMI_V3/CONFIGURATION_RESULTS/validation_runs.jsonl')
SAME = ['success', 'safe_success', 'T_last_deadline_scored_s', 'conflict', 'spacing_violation_pair_s',
        'lost_any', 'wall_contact_robot_s', 'elapsed_s']


def _rows(arm='proposed', k=2):
    if not RUNS.exists():
        pytest.skip(f'{RUNS} not available')
    out = []
    for line in RUNS.read_text().splitlines():
        r = json.loads(line)
        if 'error' not in r and r.get('arm') == arm and 'configuration' in r:
            out.append(r)
            if len(out) == k:
                break
    return out


def test_candidate_zero_is_the_guarded_pursuit_command():
    rng = np.random.default_rng(0)
    guard = rng.normal(size=(3, 3))
    cand = candidates_local(guard)
    assert cand.shape == (3, K, 3)
    assert np.allclose(cand[:, 0], guard)


@pytest.mark.parametrize('row', _rows(), ids=lambda r: r['task']['anatomy'])
def test_fixed_candidate_zero_reproduces_pursuit(row):
    scene = SceneBuilder(BaseTask(**row['task']))
    cfg = config_from(row)
    try:
        pursuit, _ = run_configuration(scene, cfg)
        rl, _ = run_configuration(scene, cfg, controller_factory=lambda ep, ctx: RLController(
            ep, ctx, policy=None, mode='fixed0'))
    finally:
        scene.close()
    for key in SAME:
        a, b = pursuit[key], rl[key]
        if isinstance(a, bool) or a is None or b is None:
            assert a == b, key
        else:
            assert float(a) == pytest.approx(float(b), abs=1e-6), key
    assert rl['candidate_counts'][0] == sum(rl['candidate_counts'])


def test_one_policy_runs_for_every_cluster_count():
    torch = pytest.importorskip('torch')
    policy = make_policy('full')
    for n in range(1, N_MAX + 1):
        self_ = torch.zeros(n, D_SELF)
        nb = torch.zeros(n, N_MAX - 1, D_NB)
        mask = torch.zeros(n, N_MAX - 1)
        mask[:, :max(n - 1, 0)] = 1.
        cand = torch.zeros(n, K, D_CAND)
        logits, value = policy(self_, nb, mask, cand)
        assert logits.shape == (n, K) and value.shape == (n,)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
