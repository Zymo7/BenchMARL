"""ORCA for disc geometry with privileged local states and a VMAS force tracker.

The incremental 2-D LP projects preferred velocity onto the speed disc and
reciprocal half planes. If infeasible, keep the last feasible solution, with
constraints sorted nearest first. This is not RVO2's infeasibility fallback.
"""

import torch


def rotate(v):
    return torch.stack((-v[..., 1], v[..., 0]), -1)


def dot(a, b):
    return (a * b).sum(-1)


def project(preferred, normals, bounds, speed=0.4):
    v = preferred * (speed / preferred.norm(dim=-1, keepdim=True).clamp_min(speed))
    for i in range(normals.size(-2)):
        n = normals[..., i, :]
        b = bounds[..., i]
        violated = dot(v, n) < b
        if not violated.any():
            continue
        # Feasible interval along n dot v = b.
        p = n * b[..., None]
        tangent = rotate(n)
        hi = (speed**2 - b.square()).clamp_min(0).sqrt()
        lo = -hi
        feasible = b <= speed
        if i:
            earlier = normals[..., :i, :]
            den = dot(earlier, tangent.unsqueeze(-2))
            rhs = bounds[..., :i] - dot(earlier, p.unsqueeze(-2))
            t = rhs / torch.where(den.abs() < 1e-7, 1.0, den)
            lo = torch.maximum(lo, t.masked_fill(den <= 1e-7, -torch.inf).amax(-1))
            hi = torch.minimum(hi, t.masked_fill(den >= -1e-7, torch.inf).amin(-1))
            feasible &= ~((den.abs() <= 1e-7) & (rhs > 1e-6)).any(-1)
        candidate = p + tangent * dot(preferred - p, tangent).clamp(lo, hi).unsqueeze(
            -1
        )
        v = torch.where((violated & feasible & (hi >= lo))[..., None], candidate, v)
    return v


def orca(s, horizon=2.0):
    agents = s.world.agents
    pos = torch.stack([a.state.pos for a in agents], 1)
    vel = torch.stack([a.state.vel for a in agents], 1)
    goals = torch.stack([g.state.pos for g in s.goals], 1)
    obs = torch.stack([o.state.pos for o in (*s.obstacles, s.blocker)], 1)
    vo = torch.zeros_like(obs)
    vo[:, -1] = s.blocker_velocity
    d = torch.cat((pos, obs), 1)[:, None] - pos[:, :, None]
    rel = vel[:, :, None] - torch.cat((vel, vo), 1)[:, None]
    r = (
        s.agent_radius
        + 0.015
        + torch.cat((pos.new_full((s.n_agents,), s.agent_radius), s.obstacle_radii))
    )
    dist2 = dot(d, d)
    near = (dist2 < (s.lidar_range + r) ** 2) & (dist2 > 1e-10)
    k = int(near.sum(-1).max())
    preferred = (goals - pos) / s.dt
    if not k:
        target = preferred * (0.4 / preferred.norm(dim=-1, keepdim=True).clamp_min(0.4))
    else:
        ix = dist2.masked_fill(~near, torch.inf).topk(k, largest=False).indices
        valid = near.gather(-1, ix)
        radius = r[ix]
        d, rel = [x.gather(-2, ix[..., None].expand(*ix.shape, 2)) for x in (d, rel)]
        length2 = dot(d, d).clamp_min(1e-10)
        overlap = length2 <= radius.square()
        inv = torch.where(overlap, 1 / s.dt, 1 / horizon)
        w = rel - d * inv[..., None]
        product = dot(w, d)
        use_cap = overlap | (
            (product < 0) & (product.square() > radius.square() * dot(w, w))
        )
        norm = w.norm(dim=-1, keepdim=True)
        cap = torch.where(
            norm > 1e-7, w / norm.clamp_min(1e-7), -d / length2.sqrt()[..., None]
        )
        side = torch.where(dot(rotate(d), w) > 0, 1.0, -1.0)
        leg = (length2 - radius.square()).clamp_min(0).sqrt()
        edge = ((side * leg)[..., None] * rotate(d) - radius[..., None] * d) / length2[
            ..., None
        ]
        normal = torch.where(use_cap[..., None], cap, edge)
        shift = torch.where(use_cap, radius * inv - norm.squeeze(-1), -dot(rel, normal))
        mobile = (ix < s.n_agents) & ~s.goal_reached[:, None].expand(
            -1, s.n_agents, -1
        ).gather(-1, ix.clamp_max(s.n_agents - 1))
        bound = dot(normal, vel[:, :, None]) + torch.where(mobile, 0.5, 1.0) * shift
        target = project(preferred, normal, bound.masked_fill(~valid, -1.0))
    return ((target - 0.75 * vel) / s.dt).clamp(-1, 1)
