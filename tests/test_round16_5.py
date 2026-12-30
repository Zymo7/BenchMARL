import numpy as np
import pytest
from examples.running.round16_5.events import spans, leads, thresholds
from examples.running.round16_5.analysis import at_threshold, paired, ARMS
from examples.running.round16_5.replay import layout, jobs
import torch


def test_calibration_and_confirmation_are_disjoint():
    plan = list(jobs())
    assert len(plan) == len(set(plan)) == 72
    assert torch.equal(layout(165201, 4), layout(165201, 6))
    assert not torch.equal(layout(165201, 4), layout(165101, 4))
    assert torch.all(
        (layout(165202, 5)[:, 26] >= 0.6) & (layout(165202, 5)[:, 26] <= 0.85)
    )


def test_span_censoring_and_reversal():
    mask = np.array([1, 1, 0, 0, 1, 1, 0, 1, 1, 0], dtype=bool)
    assert list(spans(mask, 10, -1, 13)) == [(0, 2), (4, 6), (7, 9)]
    assert list(spans(mask, 10, -1, 12)) == [(0, 2), (4, 6)]
    assert list(spans(mask, 10, 10, 20)) == [(0, 2)]
    assert list(spans(mask, 8, 13, 20, start=5)) == [(5, 6), (7, 8)]


@pytest.mark.parametrize(
    "phase,expected", [(0, 0), (1, 20), (4, 80), (5, 100), (6, 100)]
)
def test_substep_time(phase, expected):
    score = np.eye(5)[None]
    lead, early = at_threshold(score, leads(phase)[None], np.full(5, 0.5))
    assert lead.tolist() == [
        [400 + expected, 300 + expected, 200 + expected, 100 + expected, expected]
    ]
    assert early.tolist() == [[True, True, True, False, False]]


def test_misses_and_intervention():
    x = np.zeros((3, 5, len(ARMS)))
    x[0, 1, 0] = 1
    x[0, 0, 2] = x[0, 3, 2] = 1
    x[1, 4, 2] = 1
    lead, early = at_threshold(x, np.stack([leads(1)] * 3), np.full(5, 0.1))
    assert lead[2, 0] == -1
    data = paired(lead, early, "E0", "E2")
    assert data["added"] == 1 and data["earlier"] == 2 and data["earlier_ms"] == 120
    assert data["both_diff_ms"] == 100 and data["same"] == 1


def test_equal_fpr_with_ties():
    safe = np.tile(np.arange(100)[:, None], (1, 5))
    safe[94, 1] = 95
    t = thresholds(safe, 5)
    assert ((safe > t).sum(0) == 4).all()


def test_lead_gain_separates_joint_timing_from_detection():
    from examples.running.round16_5.analysis import decompose

    lead = np.full((1, 4, len(ARMS)), -1)
    lead[0, :, 0] = [120, -1, 60, -1]
    lead[0, :, 2] = [220, 180, -1, -1]
    vals = decompose(lead, np.ones((1, 4)))
    np.testing.assert_allclose(vals[0], [100, 25, 30, 25, 25])
