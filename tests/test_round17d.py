import torch
from examples.running.round17d.run import brake, permit, select, side


def test_permission_preserves_direction():
    gen = torch.Generator().manual_seed(174)
    obs = torch.rand(4096, 100, generator=gen)
    a = torch.arange(32) * torch.pi / 16
    rays = torch.stack([a.cos(), a.sin()], 1)
    u = torch.rand(4096, 2, generator=gen)
    basic = brake(u, obs[:, :2], torch.ones(len(obs), dtype=torch.bool))
    d = permit(obs, rays, u, basic)
    s = select(obs, rays, u, basic)
    m = s != 0
    assert m.any() and (~m).any() and (s * d < 0).any()
    assert torch.equal(m, d != 0)
    assert torch.equal(d[m], side(obs, rays)[m])
