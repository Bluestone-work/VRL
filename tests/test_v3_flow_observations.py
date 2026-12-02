from types import SimpleNamespace

import numpy as np

from marl.v3.local_flow_observation import LocalFlow, SCALE_MM_S


def sample(pos,offsets=(),seen=True):
    return SimpleNamespace(pos=np.asarray([pos],float),measured_axes=np.full((1,3),seen),
                           particles=[[(np.array(o),np.zeros(3)) for o in offsets]])


def test_oracle_scalar_vector_and_action_frame():
    obs=sample([1,0,0])
    args=(obs,0,0,[],1.,.1,np.array([0.,1.,0.]),np.array([0.,0.,1.]))
    truth=np.array([.1,.2,.3])
    for mode,want in [('none',[0,0,0]),('oracle_speed',[np.linalg.norm(truth),0,0]),
                      ('oracle_vector',[.2,.3,.1])]:
        extra=LocalFlow(mode).channels(*args,truth)
        np.testing.assert_allclose(SCALE_MM_S*np.sinh(extra[:3]),want,rtol=1.e-6)
        assert extra[-1]==(mode!='none')


def test_tracers_need_two_exposures_and_are_independent_of_physical_truth():
    sent=[np.zeros((1,3))]*3
    kwargs=(sent,1.,.1,np.array([1.,0,0]),np.array([0.,1.,0.]))
    sequences=[]
    for truth in [np.zeros(3),np.array([2.,1.,3.])]:
        sensor=LocalFlow('tracer')
        a=sensor.channels(sample([0,0,0],[[.2,0,0]]),0,0,*kwargs,truth)
        b=sensor.channels(sample([.05,0,0],[[.16,0,0]]),0,1,*kwargs,truth)
        c=sensor.channels(sample([.05,0,0],[[.16,0,0]]),0,1,*kwargs,truth)
        d=sensor.channels(sample([.06,0,0]),0,2,*kwargs,truth)
        assert a[-1]==d[-1]==0 and b[-1]>0
        np.testing.assert_allclose(np.sinh(b[:3])*SCALE_MM_S,[.1,0,0],atol=1.e-6)
        np.testing.assert_array_equal(b,c)
        sequences.append(b)
    np.testing.assert_array_equal(*sequences)


def test_residual_subtracts_only_commands_before_last_delivered_frame():
    sent=[np.zeros((1,3)),np.array([[.4,0,0]]),np.array([[.2,0,0]]),np.array([[-1.,0,0]])]
    sensor=LocalFlow('drift')
    args=(sent,2.,.1,np.array([1.,0,0]),np.array([0.,1.,0.]))
    sensor.channels(sample([0,0,0]),0,0,*args)
    out=sensor.channels(sample([.14,0,0]),0,2,*args)
    np.testing.assert_allclose(SCALE_MM_S*np.sinh(out[:3]),[.1,0,0],atol=1.e-6)
    assert out[-1]==1
    assert sensor.channels(sample([.15,0,0],seen=False),0,3,*args)[-1]==0
