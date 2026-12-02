from types import SimpleNamespace

import numpy as np

from marl.v3.junction_guidance import smooth_cost, stage_guides


def test_fork_exit_and_corner_preserved_while_straight_guides_are_skipped():
    pts=np.array([[0,0,0],[1,0,0],[2,0,0],[2.5,0,0],[3,0,0],[4,0,0],[4,1,0],[4,2,0]],float)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    graph=SimpleNamespace(points=pts,radius=np.ones(len(pts)),body=.08,degree=[1,2,3,2,2,2,2,1],
                          dist=abs(arc[:,None]-arc))
    assert stage_guides(graph,list(range(8)))==([0,2,4,5,7],[4])
    assert stage_guides(graph,[7])==([7],[])


def test_smoothing_cost_gates_switches_by_sensed_risk_and_progress():
    obs=np.zeros(63);obs[9:12]=1;obs[13:21]=1.6
    f=np.array([.7,0.,0.])
    assert smooth_cost(f,-f,2,2,obs,.10)>0
    assert smooth_cost(f,f,2,2,obs,.10)==0
    assert smooth_cost(f,-f,2,3,obs,.10)==0
    assert smooth_cost(f,-f,2,2,obs,0.)==0
    for idx,val in ((9,0),(13,.20),(21,1),(56,1)):
        x=obs.copy();x[idx]=val
        assert smooth_cost(f,-f,2,2,x,.10)==0


def test_current_preview_distinguishes_backslip_from_downstream_progress_and_evasion():
    from marl.v3.flow_reward import current_cost
    def cost(flow, progress, risk=0.):
        return current_cost(flow, abs(flow), 1., progress, .1, .9, .9, 1.2, risk)
    assert cost(-.5, -.1) > 0.
    assert cost(.5, -.1) == cost(-.5, .1) == cost(-.5, -.1, 1.) == 0.


def test_wall_preview_accounts_for_closing_speed_and_available_lumen():
    from marl.v3.flow_reward import current_cost
    def cost(flow, old, new, radius):
        return current_cost(0., flow, 1., 0., .1, old, new, radius, 0.)
    assert cost(.4, .32, .28, .9) > cost(.4, .28, .28, .9) > cost(0., .28, .28, .9)
    assert cost(.5, .09, .09, .09) == 0.
