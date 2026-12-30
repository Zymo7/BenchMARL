"""Round 13. Invariants, eligibility, event timing and PPO reconstruction."""

import pytest
import torch
from tensordict import TensorDict

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas._universal_navigation import EVENTS, study_events
from benchmarl.models.navigation import NavigationConfig, STUDY_MODELS
from benchmarl.models.navigation_memory import (
    bounded_write,
    sector_change,
    MemoryPolicy,
)


def model(kind):
    return NavigationConfig(kind, 32, 3, 16, "cnn").actor()


def inputs(m):
    state = {k: torch.zeros(2, 4, *v) for k, v in m.shapes.items()}
    obs = torch.rand(2, 4, 102)
    obs[..., 2:4] += 1
    reset = torch.zeros(2, 1, 1, dtype=torch.bool)
    return obs, state, reset


@pytest.mark.parametrize("kind", STUDY_MODELS)
def test_study_sequence_replay(kind):
    torch.manual_seed(19)
    m = model(kind)
    x, state, reset = inputs(m)
    seq = torch.stack([x + torch.rand_like(x) * 0.01 for i in range(9)], 1)
    starts = reset.squeeze(1)[:, None, :].repeat(1, 9, 1)
    starts[:, 0] = True
    starts[1, 4] = True
    td = TensorDict({}, batch_size=(2, 9))
    td["agents", "observation"] = seq
    td["is_init"] = starts
    for k, key in m.keys_by_name.items():
        td[key] = torch.stack([state[k]] * 9, 1)
    logits = m(td)["agents", "logits"]
    outs = []
    for i, obs in enumerate(seq.unbind(1)):
        y, state = m.step(obs, state, starts[:, i, None])
        outs.append(y)
        if i == 4:
            fresh = m.step(
                obs,
                {k: torch.zeros_like(v) for k, v in state.items()},
                torch.ones_like(reset),
            )
            torch.testing.assert_close(y[1], fresh[0][1])
            for k in state:
                torch.testing.assert_close(state[k][1], fresh[1][k][1])
    torch.testing.assert_close(logits, torch.stack(outs, 1))
    logits.square().mean().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    if kind == "M111":
        for bank in m.study.banks.values():
            for p in (
                bank.A,
                bank.write_gate.weight,
                bank.read_gate.weight,
                bank.confidence.weight,
            ):
                assert p.grad is not None and p.grad.abs().sum() > 0
    model(kind).load_state_dict(m.state_dict())


def test_matching_controls():
    counts = {
        g: sum(p.numel() for p in model(g).parameters())
        for g in ("M111", "K-static", "K-GRU")
    }
    assert all(abs(n / counts["M111"] - 1) < 0.05 for n in counts.values())
    assert len(STUDY_MODELS) == len(set(STUDY_MODELS)) == 28


def test_sector_and_signed_motion():
    p = MemoryPolicy("G111")
    old = torch.zeros(1, 32)
    old[:, 0] = 0.5
    delta = torch.tensor([[0.1, 0.0]])
    new = old.clone()
    new[:, 0] = 0.6
    diff, quality = sector_change(old, new, delta, p.directions)
    assert quality[0, 0] == 0.25 and diff.abs().max() < 1e-6
    for v in (0.7, 0.5):
        new[:, 0] = v
        e, _ = sector_change(old, new, delta, p.directions)
        assert e[0, 0].item() == pytest.approx(v - 0.6, abs=1e-6)
    e, valid = sector_change(old, new * 0, delta, p.directions)
    assert not e.any() and not valid.any()


def test_bounded_and_time_calibrated():
    m = torch.zeros(16, 8)
    for _ in range(1000):
        m = bounded_write(m * torch.rand(8), torch.rand(8), torch.rand_like(m) * 2 - 1)
        assert m.abs().max() <= 1
    torch.testing.assert_close(bounded_write(m, torch.zeros(8), m), m)
    torch.testing.assert_close(
        bounded_write(m, torch.ones(8), -torch.ones_like(m)), -torch.ones_like(m)
    )
    obs, state, reset = inputs(model("L10"))
    a = model("L10")
    with torch.no_grad():
        a.layers[0].D.fill_(0.3)
        for _ in range(4):
            _, state = a.step(obs, state, reset)
        torch.testing.assert_close(
            state["weight0"],
            torch.full_like(state["weight0"], 0.003),
            atol=1e-7,
            rtol=0,
        )


def test_controls_and_causality():
    m = model("M111")
    x, state, reset = inputs(m)
    p = m.study
    zero = torch.tensor(0.0)
    trace = {}
    _, state = p(x, state, ~reset, trace=trace)
    assert not state["E"].any() and not state["D"].any()
    z = x.clone()
    z[..., 3] += 0.02
    y, t = p(z, state, reset)
    y_off, t_off = p(z, state, reset, controls={"freezeE": True, "freezeD": True})
    torch.testing.assert_close(y, y_off)
    assert t["E"].abs().sum() > 0 and t["D"].abs().sum() > 0
    assert not t_off["E"].any() and not t_off["D"].any()
    y2, _ = p(z, t, reset, controls={"rE": zero, "rD": zero})
    # Same local sensor and command history, only the fast weights differ.
    torch.testing.assert_close(y2, p(z, t_off, reset)[0], rtol=0, atol=0)
    trace = {}
    blind = z.clone()
    blind[..., -32:] = 0
    _, tt = p(blind, t, reset, trace=trace)
    torch.testing.assert_close(tt["E"], t["E"] * 2 ** (-1 / 15))
    assert not trace["etaE"].any() and trace["rE"].min() > 0
    _, erased = p(z, t, reset, controls={"fD": torch.tensor(1.0), "freezeD": True})
    assert not erased["D"].any()
    parked = z.clone()
    parked[..., 2:4] = 0
    _, dead = p(parked, t, reset)
    assert not any(v.any() for v in dead.values())
    clean = p(z, t, reset)[0]
    z[0, 0] *= 0.25
    torch.testing.assert_close(clean[0, 1:], p(z, t, reset)[0][0, 1:])


def test_study_event_distribution():
    layouts = torch.arange(6).repeat_interleave(8)
    events = study_events(layouts, torch.arange(8).repeat(6))
    assert (events == 0).sum() == 24
    for name in ("wind", "gain", "blackout", "reverse"):
        assert (events == EVENTS.index(name)).sum() == 6
    assert set(layouts[events == EVENTS.index("reverse")].tolist()) == {3, 5}


@pytest.mark.parametrize("name", ["wind_off", "gain_off"])
def test_event_window(name):
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(
        universal=True,
        n_agents=4,
        rays=32,
        history=3,
        layout="mixed",
        disturbance=name,
        event_step=24,
        duration=40,
    )
    env = task.get_env_fun(6, True, 31, "cpu")()
    try:
        env.reset()
        s = env.scenario
        agent = s.world.agents[0]
        cmd = torch.ones(6, 2)
        for step in (23, 24, 63, 64):
            s.tick.fill_(step)
            agent.action.u = cmd.clone()
            s.process_action(agent)
            changed = cmd + s.wind if name == "wind_off" else cmd * 0.6
            torch.testing.assert_close(
                agent.action.u, changed if 24 <= step < 64 else cmd
            )
            torch.testing.assert_close(s.commands[:, 0, -1], cmd)
    finally:
        env.close()
