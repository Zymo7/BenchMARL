"""Privileged diagnostic only. No future samples or labels in the reference."""

import torch

from ..round16_5.replay import layout


def oracle(d, job, b):
    bank, seed, scene = job
    assert seed == 0
    m = layout(bank, scene)
    t = torch.arange(200)[:, None]
    clock = t - 2 * (t - 32).clamp_min(0) if scene >= 6 else t
    direction = torch.where(t >= 32, -1.0, 1.0) if scene >= 6 else 1.0
    omega = m[:, 26]
    velocity = (0.59 * omega * torch.cos(m[:, 25] + 0.1 * clock * omega) * direction)[
        ..., None
    ] * m[:, 27:]
    # Overwrite the oracle state with the current relative position and velocity.
    w = torch.cat(
        (
            d["blocker"][:, :, None, :2] - d["pos"],
            velocity[:, :, None, :] - b["raw"][..., 16:18].float().view(200, 256, 4, 2),
        ),
        -1,
    )
    pos, vel = w.flatten(1, 2).chunk(2, -1)
    radius = pos.norm(dim=-1)
    tau = (-(pos * vel).sum(-1) / vel.square().sum(-1).clamp_min(1e-8)).clamp_min(0)
    gaps = torch.stack(
        [
            (pos + vel * tau.clamp_max(h)[..., None]).norm(dim=-1) - 0.19
            for h in (0.1, 0.3, 0.5)
        ],
        -1,
    )
    # Keep E0 competing objects. Replace only returns attributable to the disc.
    theta = torch.arange(32) * torch.pi / 16
    proj = pos @ torch.stack((theta.cos(), theta.sin()))
    disc = 0.09**2 - radius[..., None].square() + proj.square()
    rays = 1 - b["raw"][..., 20:52].float()
    match = (
        (disc >= 0)
        & (proj > 0)
        & ((proj - disc.clamp_min(0).sqrt() - rays).abs() < 0.002)
    )
    seen = (
        match.unflatten(-1, (8, 4))
        .gather(-1, rays.unflatten(-1, (8, 4)).argmin(-1, keepdim=True))
        .squeeze(-1)
    )
    dist = b["dist"]
    others = (
        (dist[..., None] - 0.1 + 0.1 * b["base"][..., 3:6])
        .masked_fill(seen[..., None], 10.0)
        .amin(-2)
    )
    scores = (b["base"][..., 8] - 25 * (dist - 0.12)).masked_fill(seen, -100.0).amax(-1)
    return torch.minimum(gaps, others).clamp(0, 0.5), torch.maximum(
        scores, 25 * (0.005 - gaps[..., 2])
    )
