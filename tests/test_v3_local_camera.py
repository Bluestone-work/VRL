import numpy as np

from marl.v3.local_camera import (ACTION_SETS, FEATURE_COUNT, ProjectedLumen, observation,
                                  references, rule_choice)


def test_pruning_preserves_common_actions_at_any_target_orientation():
    for goal in ([1.,1.,.5], [0.,0.,1.], [0.,0.,0.]):
        moves, _ = references(np.array(goal), np.array([0.,0.,1.]), 12)
        reduced, _ = references(np.array(goal), np.array([0.,0.,1.]), 8)
        assert np.allclose(reduced, moves[[ACTION_SETS[12].index(i) for i in ACTION_SETS[8]]])
        assert np.allclose(moves[-1], 0.)
        assert np.isfinite(moves).all()


def test_camera_slots_preserve_recent_command_and_nearest_visible_objects():
    z = np.zeros(3)
    detections = [(np.array([i,0.,0.]),z) for i in range(7,0,-1)]
    obs = observation(z,z,z,np.ones(3),[1,1,0],.1,np.ones(8),detections)
    assert len(obs) == FEATURE_COUNT
    assert np.allclose(obs[6:13], [1,1,1,1,1,0,.1])
    slots = obs[21:].reshape(-1,7)
    assert np.all(slots[:,0] == 1) and np.allclose(slots[:,1],np.arange(1,6))


def test_projected_clearances_are_two_view_rays_and_rule_reacts_to_particle():
    start = np.zeros(3)
    silhouette = ProjectedLumen(np.array([[-3.,0.,0.],[3.,0.,0.]]),np.array([[0,1]]),np.array([.4,.4]),start)
    walls = silhouette.rays(start)
    assert np.allclose(walls[[0,1,4,5]],1.6)
    assert np.allclose(walls[[2,3,6,7]],.4,atol=.06)
    goal = np.array([2.,0.,0.])
    refs,_ = references(goal,np.array([0.,0.,1.]),12)
    def choose(items):
        return rule_choice(observation(goal,start,start,start,[1,1,1],0.,walls,items),refs)
    assert choose([])==0 and choose([(np.array([.4,0,0]),start)])!=0
