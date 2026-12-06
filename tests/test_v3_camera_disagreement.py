import numpy as np

from scripts.v3 import camera_disagreement_rollout as run
from scripts.v3.camera_disagreement_value import paired_returns


def frame(angle, length=.7):
    x = np.zeros(114, np.float32)
    x[40:43] = (length, 0, 0)
    a = np.deg2rad(angle)
    x[43:46] = (length*np.cos(a), length*np.sin(a), 0)
    x[49] = np.linalg.norm(x[40:43]-x[43:46])
    return x


def test_only_first_consecutive_segment_is_treated_and_length_threshold_applies():
    x, agree = frame(15), frame(2)
    assert not run.disagreement(frame(30, .02))
    assert not run.disagreement(frame(180, 0))
    called = []
    def choose(s):
        called.append(s)
        return 3
    seg = run.Segment(choose)
    assert [seg(f) for f in (agree, x, x, agree, x)] == [2, 3, 3, 2, 2]
    assert len(called) == 1 and seg.duration == 2 and seg.eligible == 3


def test_paired_terminal_return_costs_and_bounded_auxiliary_signal():
    endings = ['collision', 'timeout', 'success', 'lost', 'success']
    rows = [dict(ending=e, time_s=5, deadline_s=10, near_s=0) for e in endings]
    rows[-1]['near_s'] = 10
    np.testing.assert_allclose(paired_returns(dict(runs=rows)), [-1.2, -1, 0, -1.2, -.04])
