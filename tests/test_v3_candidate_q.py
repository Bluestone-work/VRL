import numpy as np
import torch

from marl.v3.candidate_q import CandidateQ, describe_moves
from marl.v3.local_camera import references
from marl.v3.navigation_controls import OBS_SIZE


def test_candidate_values_and_features_follow_the_direction_when_indices_are_permuted():
    obs = np.zeros(OBS_SIZE, np.float32)
    obs[:3] = [1., .2, 0.]
    obs[9:12] = 1
    obs[13:21] = .8
    moves,_ = references(obs[:3],np.array([0.,0.,1.]),12)
    features = describe_moves(obs,moves,1.,.5,.08)
    order = np.arange(11,-1,-1)
    np.testing.assert_allclose(describe_moves(obs,moves[order],1.,.5,.08),features[order])
    def history(f):
        return torch.from_numpy(np.tile(np.r_[obs,f.ravel()],(1,4,1)))
    net = CandidateQ(OBS_SIZE,12)
    mask = torch.ones((1,12),dtype=torch.bool)
    q = net(history(features),mask).detach().numpy()[0]
    np.testing.assert_allclose(net(history(features[order]),mask).detach().numpy()[0],q[order],atol=1e-6)


def test_preview_uses_measured_disturbance_only_and_checks_dynamic_particle_path():
    obs = np.zeros(OBS_SIZE,np.float32)
    obs[:3]=[1.,0.,0.]
    obs[13:21]=1.
    moves,_=references(obs[:3],np.array([0.,0.,1.]),12)
    obs[3]=.4
    unobserved=describe_moves(obs,moves,1.,.5,.08)
    obs[9:12]=1
    observed=describe_moves(obs,moves,1.,.5,.08)
    assert observed[0,3] > unobserved[0,3]
    obs[21:28]=[1.,.35,0.,0.,-.4,0.,0.]
    seen=describe_moves(obs,moves,1.,.5,.08)
    assert seen[0,5] < .001 and observed[0,5]>1.


def test_bounded_controller_preserves_prior_at_init_and_limits_pairwise_correction():
    obs = np.zeros(OBS_SIZE,np.float32)
    obs[:3]=[1.,0.,0.]
    obs[13:21]=1.
    moves,_ = references(obs[:3],np.array([0.,0.,1.]),12)
    description = describe_moves(obs,moves,1.,.5,.08)
    history = torch.from_numpy(np.tile(np.r_[obs,description.ravel()],(1,4,1)))
    mask = torch.ones((1,12),dtype=torch.bool)
    net = CandidateQ(OBS_SIZE,12,correction_limit=.12)
    with torch.no_grad():
        initial = net(history,mask)
        net.score[-1].weight.fill_(100.)
        changed = net(history,mask)-initial
    assert float(changed.max()-changed.min())<=.24001
