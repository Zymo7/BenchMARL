import math
import torch
from examples.running.round17b.run import brake, steer, side, jobs, blocks, FRESH


def test_turn_budget():
    torch.manual_seed(172)
    u = 2 * torch.rand(5000, 2) - 1
    v = torch.randn_like(u)
    m = torch.rand(len(u)) > 0.3
    for sign in [1.0, -1.0]:
        y = steer(u, v, m, torch.full((len(u),), sign))
        assert (y.abs() <= 1).all()
        assert ((y - u).norm(dim=-1) <= (brake(u, v, m) - u).norm(dim=-1) + 2e-6).all()
        assert torch.equal(y[~m], u[~m])
    assert torch.equal(steer(u, v * 0, m, torch.ones(len(u))), u)


def test_local_turn():
    obs = torch.zeros(3, 102)
    obs[:, 0] = 0.2
    obs[0, -28] = 1
    obs[1, -4] = 1
    obs[2, 3] = -1
    t = torch.arange(32) * math.pi / 16
    rays = torch.stack((t.cos(), t.sin()), -1)
    s = side(obs, rays)
    assert s.tolist() == [-1.0, 1.0, -1.0]
    y = steer(torch.zeros(3, 2), obs[:, :2], torch.ones(3, dtype=torch.bool), s)
    torch.testing.assert_close(y, torch.stack((torch.full((3,), -0.64), s * 0.48), -1))


def test_fixed_inputs():
    j = list(jobs())
    assert len(j) == 174 and len(blocks()) == 54
    for b in blocks():
        v = [r for r in j if r[0] == b]
        assert len({r[3] for r in v}) == 1
        assert len(v) == (4 if b[0] in FRESH else 3)
