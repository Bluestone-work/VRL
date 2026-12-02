import numpy as np
import torch

from marl.v3.centerline_actions import NAVIGATION_ACTION_IDS
from marl.v3.waypoint_dqn import FEATURES, HISTORY
from marl.v3.waypoint_ippo import IPPOWaypointController, WaypointActorCritic, advantages_by_cluster


def test_gae_stays_with_cluster_and_stops_at_takeover():
    # Cluster 0 begins a separate segment after transition 2. Cluster 1 is interleaved.
    owners = [0, 1, 0, 0, 1]
    rewards = [1., 10., 2., 20., 11.]
    discounts = [.9, .8, 0., 0., 0.]
    values = [2., 3., 4., 5., 6.]
    expected = [1 + .9*4 - 2 + .9*.5*(2-4), 10 + .8*6 - 3 + .8*.5*(11-6), -2, 15, 5]
    np.testing.assert_allclose(advantages_by_cluster(owners, rewards, discounts, values, .5), expected)


def test_ippo_respects_identical_stable_ids_and_mask_in_both_modes():
    ctrl = object.__new__(IPPOWaypointController)
    ctrl.policy = WaypointActorCritic()
    ctrl.sampling_rng = torch.Generator().manual_seed(7)
    assert ctrl.policy.action_ids == NAVIGATION_ACTION_IDS
    history = np.zeros((HISTORY, FEATURES + 2), np.float32)
    masks = np.eye(len(NAVIGATION_ACTION_IDS), dtype=bool)
    for training in [True, False]:
        ctrl.collect = training
        for i, mask in enumerate(masks):
            assert ctrl.choose_policy_action(history, mask) == i
