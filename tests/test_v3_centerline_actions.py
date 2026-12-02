"""Checks for branch turns and upstream motion that a global XYZ lattice cannot express."""
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from marl.v3.centerline_actions import ACTION_NAMES, HOLD, CenterlineActions, arc_sample, centerline_action_ids, centerline_risk, screen_diagonals, section_frame
from marl.v3.waypoint_dqn import FEATURES, HISTORY, WaypointQ


def test_targets_follow_chosen_branch_and_reverse_on_same_edge():
    pts = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., -1., 0.]])
    dist = np.array([[0., 1., 2., 2.], [1., 0., 1., 1.], [2., 1., 0., 2.], [2., 1., 2., 0.]])
    graph = SimpleNamespace(points=pts, radius=np.ones(4), dist=dist,
                            path=lambda b, k: [b, k] if b != k else [k])
    tree = SimpleNamespace(normals=np.tile([0., 1., 0.], (4, 1)))
    ep = SimpleNamespace(env=SimpleNamespace(tree=tree), sensor=SimpleNamespace(ends=[[0, 1]]),
                         ctl=SimpleNamespace(body=.08))
    est = SimpleNamespace(pos=np.array([[.8, 0., 0.]]), edge=[0], station=[1])
    catalog = CenterlineActions(1, .5)
    moves, frame, _ = catalog.candidates(ep, est, 0, graph, 2)
    np.testing.assert_allclose(est.pos[0] + moves[0], [1., .3, 0.], atol=1e-8)
    np.testing.assert_allclose(moves[HOLD], [0., 0., 0.])
    back, reverse, _ = catalog.candidates(ep, est, 0, graph, 0)
    np.testing.assert_allclose(back[0], [-.5, 0., 0.])
    np.testing.assert_allclose(reverse, frame * np.array([[-1], [1], [-1]]))
    # The delayed matcher still reports the parent while the estimate is 0.4 mm into the daughter.
    est.pos[0] = [1., .4, 0.]
    progressed, _, _ = catalog.candidates(ep, est, 0, graph, 2)
    np.testing.assert_allclose(est.pos[0] + progressed[0], [1., .9, 0.], atol=1e-8)


def test_degenerate_junction_and_section_remain_orthonormal():
    tangent = np.array([1., 0., 0.])
    frame = section_frame(tangent, tangent)
    pts = np.array([[0., 0., 0.], [0., 0., 0.], [0., 0., 1.]])
    pos, radius, f = arc_sample(pts, np.array([.3, .3, .1]), .25, frame)
    np.testing.assert_allclose(pos, [0., 0., .25])
    np.testing.assert_allclose(radius, .25)
    np.testing.assert_allclose(f @ f.T, np.eye(3))
    np.testing.assert_allclose(np.linalg.det(f), 1.)


def test_centerline_network_scores_same_mask_as_rules():
    mask = torch.zeros(2, len(ACTION_NAMES), dtype=torch.bool)
    mask[0, 2] = mask[1, HOLD] = True
    q = WaypointQ(centerline=True)(torch.zeros(2, HISTORY, FEATURES + 2), mask)
    assert q.argmax(1).tolist() == [2, HOLD]


def test_rule_changes_choice_for_a_detected_obstacle():
    actions = CenterlineActions(1, .5)
    moves = np.array([[.5, 0., 0.], [.25, 0., 0.], [.5, .25, 0.], [0., 0., 0.]])
    clear = actions.rule_scores(moves, [], [], .5, 2., .08)
    blocked = actions.rule_scores(moves, [(np.array([.45, 0., 0.]), np.zeros(3))], [], .5, 2., .08)
    assert clear.argmax() == 0
    assert blocked.argmax() != 0


def test_assigned_daughter_disambiguates_overlapping_lumens():
    # The observed segment is the sibling; the estimate is just inside the selected daughter.
    from scipy.sparse.csgraph import shortest_path

    pts = np.array([[0., 0., 0.], [1., 0., 0.], [1., .1, 0.], [2., .2, 0.]])
    edges = np.array([[0, 1], [0, 2], [2, 3]])
    weights = np.zeros((4, 4))
    for a, b in edges:
        weights[a, b] = weights[b, a] = np.linalg.norm(pts[b] - pts[a])
    graph = SimpleNamespace(points=pts, radius=np.full(4, .4), dist=shortest_path(weights),
                            path=lambda a, b: { (0, 3): [0, 2, 3] }[(a, b)])
    tree = SimpleNamespace(normals=np.tile([0., 0., 1.], (4, 1)))
    ep = SimpleNamespace(env=SimpleNamespace(tree=tree), sensor=SimpleNamespace(ends=edges),
                         ctl=SimpleNamespace(body=.08))
    est = SimpleNamespace(pos=np.array([[.35, .035, 0.]]), edge=[0], station=[0])
    space = CenterlineActions(1, .5)
    moves, frame, _ = space.candidates(ep, est, 0, graph, key=3, approach=0)
    assert space.edges[0] == 1 and frame[0, 0] > 0
    assert moves[0, 0] > .48
    # Further along the sibling, geometric proximity alone is insufficient.
    est.pos[0] = [.8, .08, 0.]
    space.candidates(ep, est, 0, graph, key=3, approach=0)
    assert space.edges[0] == 0


def test_compact_q_mask_preserves_original_action_ids():
    ids = (0, 2, 4, 6, 8, 10, HOLD)
    net = WaypointQ(centerline=True, action_ids=ids)
    mask = torch.eye(len(ids), dtype=torch.bool)
    q = net(torch.zeros(len(ids), HISTORY, FEATURES + 2), mask)
    assert q.shape == mask.shape
    assert tuple(net.action_ids[i] for i in q.argmax(1).tolist()) == ids


@pytest.mark.parametrize('ids', [(1, 12), (0, 1), (0, 2, 2, 12), (0, 4, 3, 12), (0, 0.5, 12)])
def test_invalid_centerline_subset_rejected(ids):
    with pytest.raises(ValueError):
        centerline_action_ids(ids)


def test_adaptive_diagonals_preserve_observable_risk_and_only_exit():
    all_moves = np.ones(13, dtype=bool)
    advance = np.array([.7, 0., 0.])
    track = (np.array([1.6, 0., 0.]), np.zeros(3))
    for clearance, obstacles, peers, expected in [
        (1., [], [], (False, False, False)),
        (.1, [], [], (True, False, False)),
        (1., [], [track], (False, True, False)),
        (1., [(advance, np.zeros(3))], [], (False, False, True)),
    ]:
        risk = centerline_risk(clearance, advance, obstacles, peers, .5, .08, 2.)
        assert risk == expected
        mask, reason = screen_diagonals(all_moves, risk)
        assert mask.sum() == (13 if any(risk) else 9)
        assert reason == ('risk' if any(risk) else 'reduced')
    only_exit = np.zeros(13, dtype=bool)
    only_exit[[7, HOLD]] = True
    mask, reason = screen_diagonals(only_exit, (False, False, False))
    assert reason == 'fallback'
    np.testing.assert_array_equal(mask, only_exit)


def test_obstacle_warning_treats_equal_surface_gaps_equally():
    from marl.v3.waypoint_dqn import clearance_costs

    env = SimpleNamespace(positions_mm=np.array([[0., 0., 0.], [.2, 0., 0.], [.01, 0., 0.]]),
                          body_radius=np.array([.08, .02, .02]), active=np.array([True, True, False]))
    np.testing.assert_allclose(clearance_costs(env, 1, [.1]), [[.25], [.25]])
    env.active[1] = False
    np.testing.assert_allclose(clearance_costs(env, 1, [-.01]), [[1.], [0.]])
    np.testing.assert_allclose(clearance_costs(env, 1, [.3]), [[0.], [0.]])
