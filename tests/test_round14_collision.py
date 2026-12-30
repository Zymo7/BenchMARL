"""Regression tests for substep scoring in the round 14 native evaluator."""

import pytest
import torch

from examples.running.round14.collision import CollisionRecorder, clearances, positions
from examples.running.round14.world import scenario


def fixture(n=4):
    s = scenario(n)
    s.set_evaluation_layouts(("static", "moving"))
    torch.manual_seed(142909)
    s.env_reset_world_at(None)
    s.three_step_cost = 0.0
    return s


def test_first_stage_and_endpoint_are_distinct():
    s = fixture()
    log = CollisionRecorder(s)
    gaps = torch.full((7, 4, 4, 3), 1.0)
    # First contact at the blocker update. A later peer event is not a first.
    gaps[0, 0, 2, 2] = -0.03
    gaps[3, 0, 0, 0] = -0.04
    # One instantaneous, inclusive threshold event during integration.
    gaps[1, 1, 1, 1] = 0.005
    gaps[1, 1, 2, 2] = 0.005
    # post_step restoration of a parked agent can produce a new proximity.
    gaps[6, 2, 3, 0] = 0.004
    gaps[6, 3, 2, 0] = 0.00501
    parked = torch.zeros(4, 4, dtype=torch.bool)
    parked[2, 3] = True
    live = torch.ones(4, dtype=torch.bool)
    near, fresh = log.observe(gaps, torch.tensor([5.0, 0.0, 0.0, 0.0]), live, parked, 1)
    assert fresh[0].tolist() == [False, False, True, False]
    assert fresh[1].tolist() == [False, True, True, False]
    assert near[0, 0].item() == pytest.approx(-0.04)
    # No events after team termination. The remaining first event is immutable.
    gaps.fill_(-0.5)
    live[1:] = False
    _, fresh = log.observe(gaps, torch.ones(4), live, parked, 2)
    assert not fresh.any()
    result = log.result(torch.tensor([True, True, True, False]))
    assert result["outcome"].tolist() == [1, 1, 1, 2]
    assert result["endpoint_outcome"].tolist() == [1, 0, 1, 2]
    assert result["first_phase"].tolist() == [0, 1, 6, -1]
    assert result["first_time"].tolist() == [1, 1, 1, -1]
    assert result["endpoint_first_time"].tolist() == [2, -1, 1, -1]
    assert result["first_parked"].tolist() == [False, False, True, False]
    assert result["first"][0].tolist() == [False, False, True]
    assert result["first"][1].tolist() == [False, True, True]
    assert result["force_step"].tolist() == [1, -1, -1, -1]
    assert result["peak_force"].tolist() == [5.0, 0.0, 0.0, 0.0]
    assert result["control_gap"][1] > 0.005 and result["gap"][1] <= 0.005


def test_geometry_and_no_self_contact():
    p = torch.tensor([[[0.0, 0.0], [0.22, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    fixed = torch.tensor([[[0.0, 0.25]]])
    blocker = torch.tensor([[1.0, 1.18]])
    mask = torch.eye(4, dtype=torch.bool)
    gaps = clearances(p.expand(7, -1, -1, -1), fixed, blocker, mask)
    assert gaps.shape == (7, 1, 4, 3)
    assert gaps[0, 0, 0, 0].item() == pytest.approx(0.02, abs=1e-7)
    assert gaps[0, 0, 0, 1].item() == pytest.approx(0.0, abs=1e-7)
    assert gaps[0, 0, 3, 2].item() == pytest.approx(-0.01, abs=1e-7)


def commands(s):
    for a in s.world.agents:
        a.action.u = torch.zeros_like(a.state.pos)
        s.env_process_action(a)


def test_physics_contact_rebounds_before_endpoint():
    # Move the blocker into the agent before integration. VMAS's repulsion
    # separates them by the endpoint. The observer must not change the state.
    obs, ref = fixture(), fixture()
    for s in (obs, ref):
        dest = s.world.agents[0].state.pos.clone()
        dest[:, 0] += 0.16
        s.blocker_position = lambda value=dest: value
        commands(s)
    log = CollisionRecorder(obs)
    log.advance(torch.ones(4, dtype=torch.bool), 1)
    ref.pre_step()
    ref.world.step()
    ref.post_step()
    result = log.result(obs.done())
    assert torch.equal(positions(obs.world.agents), positions(ref.world.agents))
    assert torch.equal(obs.scans, ref.scans)
    assert (result["first_phase"] == 0).all()
    assert result["first"][:, 2].all()
    assert (result["peak_force"] > 14).all()
    assert (result["endpoint_gap"] > 0.005).all()
    assert (result["gap"] < 0).all()
    assert "_integrate_state" not in vars(obs.world)


def test_instrumentation_is_removed_on_failure(monkeypatch):
    s = fixture()
    commands(s)
    log = CollisionRecorder(s)

    def fail():
        raise RuntimeError("abort")

    monkeypatch.setattr(s.world, "step", fail)
    with pytest.raises(RuntimeError, match="abort"):
        log.advance(torch.ones(4, dtype=torch.bool), 1)
    assert "_integrate_state" not in vars(s.world)


def test_continuous_blocker_force_and_scoring_clocks(monkeypatch):
    s = fixture()
    w = s.world
    log = CollisionRecorder(s, continuous=True)
    force_positions = []
    force_fn = w._apply_vectorized_enviornment_force

    def sampled_force():
        force_positions.append(s.blocker.state.pos.clone())
        force_fn()

    monkeypatch.setattr(w, "_apply_vectorized_enviornment_force", sampled_force)
    recorded = []
    observe = log.observe

    def sampled_gaps(gaps, *args):
        recorded.append(gaps.clone())
        return observe(gaps, *args)

    monkeypatch.setattr(log, "observe", sampled_gaps)
    for step in range(1, 4):
        commands(s)
        start = s.blocker.state.pos.clone()
        log.advance(torch.ones(4, dtype=torch.bool), step)
        times = torch.arange(6)[:, None] / 5 + (step - 1)
        y = 0.59 * torch.sin(s.phase_offset + times * s.dt * s.speed)
        expected = y[..., None] * s.rotation[:, 1]
        expected[:, :2] = 9
        torch.testing.assert_close(torch.stack(force_positions[-5:]), expected[:-1])
        assert torch.equal(force_positions[-5], start)
        assert torch.equal(s.blocker.state.pos, s.blocker_position())
        torch.testing.assert_close(s.blocker_velocity, (expected[-1] - start) / s.dt)
        expected_gaps = (
            (torch.stack(log._states[:6]) - expected[:, :, None]).norm(dim=-1)
            - 0.1
            - 0.09
        )
        torch.testing.assert_close(recorded[-1][:6, ..., 2], expected_gaps)
        assert "_integrate_state" not in vars(w)


def test_continuous_path_contact_during_step():
    s = fixture()
    start = s.world.agents[0].state.pos.clone()
    start[:, 0] -= 0.3
    s.blocker.set_pos(start, None)

    def path(tick=None):
        tick = s.tick if tick is None else tick
        point = start.clone()
        point[:, 0] += 0.6 * tick
        return point

    s.blocker_position = path
    commands(s)
    log = CollisionRecorder(s, continuous=True)
    log.advance(torch.ones(4, dtype=torch.bool), 1)
    result = log.result(s.done())
    assert (result["first_phase"] == 1).all()
    assert result["first"][:, 2].all()
    assert (result["peak_force"] > 0).all()
