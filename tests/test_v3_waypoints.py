from types import SimpleNamespace

import numpy as np
import torch

from marl.v3.vessel_graph import VesselGraph
from marl.v3.waypoint_dqn import DIRECTIONS, FEATURES, HISTORY, WAIT, WaypointQ


def test_key_points_preserve_leg_order_after_backtracking():
    graph = object.__new__(VesselGraph)
    graph.points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [1, 1, 0]])
    graph.degree = np.array([1, 3, 2, 1, 1])
    config = SimpleNamespace(routes=[[0, 1, 2, 3, 2, 1, 4]], release_stations=[0], tours=[[0, 1]])
    assert graph.key_path_points(config, [3, 4], max_gap_mm=10.) == [[[0, 1, 3], [3, 1, 4]]]


def test_masked_argmax_keeps_wait_when_no_direction_is_feasible():
    torch.manual_seed(17)
    net = WaypointQ()
    mask = torch.zeros(1, len(DIRECTIONS), dtype=torch.bool)
    mask[0, WAIT] = True
    q = net(torch.zeros(1, HISTORY, FEATURES), mask)
    assert torch.isfinite(q).all() and q.argmax(1).item() == WAIT
    assert len(set(map(tuple, DIRECTIONS))) == 27
    np.testing.assert_allclose(np.linalg.norm(DIRECTIONS[:WAIT], axis=1), 1.)
