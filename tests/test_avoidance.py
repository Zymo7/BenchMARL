import pytest
import torch
from benchmarl.models.avoidance import Avoidance, risk_gate
from benchmarl.algorithms.ippo import CensoredTanhNormal
from benchmarl.models.navigation_memory import MemoryPolicy
from examples.running.round14.train import log_prob, gae
from examples.running.round14.world import BRANCHES, World, geometry, scenario, predict
from benchmarl.environments.vmas._universal_navigation import three_step_risk


@pytest.mark.parametrize("branch", ("P3", *BRANCHES))
def test_freeze_and_sequence(branch):
    torch.manual_seed(12)
    m = Avoidance(branch)
    p = MemoryPolicy("P3")
    p.load_state_dict({k: v for k, v in m.state_dict().items() if k in p.state_dict()})
    obs = torch.rand(10, 3, 4, 102)
    obs[..., 2:4] += 1
    reset = torch.zeros(10, 3, 1, 1, dtype=torch.bool)
    reset[0] = True
    reset[4, 1] = True
    y, _ = p(obs[0], m.initial(3), reset[0])
    z, _ = m.step(obs[0], m.initial(3), reset[0])
    torch.testing.assert_close(y, z, atol=0, rtol=0)
    if branch != "P3":
        assert all(x.requires_grad == (branch == "Joint") for x in m.scan.parameters())
        with torch.no_grad():
            m.out.weight.uniform_(-1, 1)
    init = state = m.initial(3)
    hist = []
    outputs = []
    for t in range(10):
        hist.append(state["history"])
        z, state = m.step(obs[t], state, reset[t])
        outputs.append(z)
        if t == 4:
            fresh, new = m.step(obs[t], m.initial(3), reset[t])
            for k, v in state.items():
                torch.testing.assert_close(new[k][1], v[1])
            torch.testing.assert_close(z[1], fresh[1])
        if "E" in state:
            assert state["E"].abs().max() <= 1
    out = m.sequence(obs, torch.stack(hist), reset, init)
    torch.testing.assert_close(out, torch.stack(outputs))
    out.square().mean().backward()
    assert all(v.grad is None or v.grad.isfinite().all() for v in m.parameters())
    if m.banks:
        assert m.banks["E"].A.grad.abs().sum() > 0
        assert m.banks["E"].read_gate.weight.grad.abs().sum() > 0
        assert m.banks["E"].write_gate.weight.grad.abs().sum() > 0
    if branch != "P3":
        controls = {
            k: torch.ones(3, 4, 1, dtype=torch.bool)
            if k == "off"
            else torch.zeros(3, 4, 1, dtype=torch.bool)
            for k in ("off", "freeze", "clear", "shuffle")
        }
        off, _ = m.step(obs[-1], state, reset[-1], intervention=controls)
        expected, _ = p(obs[-1], state, reset[-1])
        torch.testing.assert_close(off, expected, atol=0, rtol=0)


def test_gate():
    obs = torch.zeros(5, 102)
    obs[1, 6:] = 0.6
    obs[2, 6:38] = 0.35
    obs[2, 38:70] = 0.48
    obs[2, 70:] = 0.6
    obs[3, 70:] = 0.6
    obs[4, 70:] = 0.89
    torch.testing.assert_close(
        risk_gate(obs, torch.full((5, 1), 2.0)).flatten(),
        torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0]),
    )


def test_ippo():
    torch.manual_seed(42)
    loc = torch.randn(256, 2, requires_grad=True)
    sig = (torch.rand(256, 2) + 0.5).requires_grad_()
    a = (torch.randn_like(sig) * 5).tanh().clamp(-0.999999, 0.999999)
    ref = CensoredTanhNormal(loc, sig).log_prob(a)
    val = log_prob(loc, sig, a)
    torch.testing.assert_close(val, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(val.sum(), (loc, sig)),
        torch.autograd.grad(ref.sum(), (loc, sig)),
    )
    a = torch.ones(3, 2, 1)
    done = torch.tensor([[False, False], [True, True], [False, False]])
    term = done.clone()
    term[1, 0] = False
    adv, _ = gae(a, done, term, a, a)
    torch.testing.assert_close(adv[1, :, 0], torch.tensor([0.99, 0.0]))
    torch.testing.assert_close(
        adv[0, :, 0], torch.tensor([0.99 + 0.99 * 0.9 * 0.99, 0.99])
    )


def test_prediction_and_reset():
    s = scenario(512)
    s.fixed_layouts = torch.arange(512) % 4
    s.env_reset_world_at(None)
    w = World(geometry(s), training=True)
    p = w.pos
    obs = w.obstacles(w.bank[:128], w.tick)
    u = torch.randn_like(p)
    vel = torch.randn_like(p)
    ref = three_step_risk(
        torch.cat((p, obs), 1)[:, None] - p[:, :, None],
        torch.cat((vel, torch.zeros_like(obs)), 1)[:, None],
        vel,
        u,
        w.contact,
    )
    torch.testing.assert_close(
        ref, predict(p, vel, u, obs, w.bv, w.contact, 3, 0.03)[0]
    )
    w.tick[1::2] = 199
    data = w.step(u)
    assert data["done"].sum() == 64 and w.cursor == 192 and not w.tick[1::2].any()
    assert not w.vel[1::2].any() and not w.last[1::2].any()
    torch.testing.assert_close(w.scans[1::2, :, 0], w.scans[1::2, :, 2])
