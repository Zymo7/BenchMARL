import torch
from examples.running.round15.maps import generate, StaticWorld
from examples.running.round15.evaluate import (
    environment,
    WindowPolicy,
    CollisionRecorder,
)


def test_static_and_matched():
    m = generate("test")
    s = environment(m)
    for t in [0, 1, 37, 150]:
        pos = s.blocker_position(torch.full_like(s.tick, t))
        assert torch.equal(pos[:1024], s.blocker.state.pos[:1024])
        for a, b in [(1, 4), (3, 5)]:
            u, v = pos.view(6, 256, 2)[[a, b]]
            assert torch.equal(u, v) == (t == 0)
    assert not generate("train0")[:, 26].any()


@torch.no_grad()
def test_matching_physics():
    m = generate("val")
    w = StaticWorld(m)
    s = environment(m)
    log = CollisionRecorder(s, continuous=True)
    for t in range(85):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        torch.testing.assert_close(obs, w.observation(), atol=0.005, rtol=0)
        # Align the solver inputs each step so repeated contact impulses
        # don't amplify small floating point differences across the rollout.
        w.pos.copy_(torch.stack([a.state.pos for a in s.world.agents], 1))
        w.vel.copy_(obs[..., :2])
        w.scans.copy_(s.scans)
        u = (obs[..., 2:4] * 4).clamp(-1, 1)
        for i, a in enumerate(s.world.agents):
            a.action.u = u[:, i].clone()
            s.env_process_action(a)
        log.advance(torch.ones(len(m), dtype=torch.bool), t + 1)
        rec = w.step(u)
        torch.testing.assert_close(rec["reward"], s.step_reward, atol=0.002, rtol=0)
        assert torch.equal(s.goal_reached, w.arrived)
        assert torch.equal(s.had_contact, w.hit)


def test_window_reset_sequence_and_grad():
    torch.manual_seed(5)
    p = WindowPolicy()
    torch.nn.init.normal_(p.out.weight)
    state = p.initial(3)
    obs = torch.rand(12, 3, 4, 102)
    obs[..., 2] += 1
    reset = torch.zeros(12, 3, 1, 1, dtype=torch.bool)
    reset[0] = True
    reset[6, 1] = True
    outputs = []
    hist = []
    for i, (o, r) in enumerate(zip(obs, reset)):
        hist.append(state["history"])
        old = state["E"]
        y, state = p.step(o, state, r)
        outputs.append(y)
        if i == 3:
            assert state["E"].abs().sum() > 0
        if i == 6:
            assert not state["E"][1].any()
        if i % 4 != 3:
            assert torch.equal(old[0], state["E"][0])
    init = p.initial(3)
    init.pop("history")
    y = p.sequence(obs, torch.stack(hist), reset, init)
    torch.testing.assert_close(y, torch.stack(outputs), atol=1e-5, rtol=1e-5)
    y.sum().backward()
    assert p.banks["E"].D.grad.abs().sum() > 0
