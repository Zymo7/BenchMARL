import torch
from examples.running.round17c.run import select, brake


def test_select():
    angle = torch.arange(32) * torch.pi / 16
    rays = torch.stack((angle.cos(), angle.sin()), 1)
    obs = torch.zeros(4, 100)
    obs[:, 0] = 0.5
    for frame in range(3):
        for i, k in enumerate([0, 8, 24, 8]):
            obs[i, 4 + 32 * frame + k] = 0.8
    u = torch.zeros(4, 2)
    u[3, 0] = -1
    basic = brake(u, obs[:, :2], torch.ones(4, dtype=torch.bool))
    assert select(obs, rays, u, basic).tolist() == [0, -1, 1, 0]
