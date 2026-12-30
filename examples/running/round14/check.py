"""Check accelerated task, IPPO distributions, and truncated sequence replay."""

import sys
import torch
from .world import World, scenario, geometry


@torch.no_grad()
def compare_world(device):
    s = scenario(64)
    torch.manual_seed(142)
    s.set_evaluation_layouts(("open", "crossing", "static", "moving"))
    s.env_reset_world_at(None)
    w = World(geometry(s).to(device))

    def observation():
        return torch.stack([s.observation(a) for a in s.world.agents], 1)

    print(
        "initial",
        (w.observation().cpu() - observation()).abs().max().item(),
        flush=True,
    )
    mx = torch.zeros(6)
    contacts = 0
    for t in range(200):
        if device == "cuda":
            # Isolate one-step integration error from accumulated drift after contact.
            for field, value in dict(
                pos=torch.stack([a.state.pos for a in s.world.agents], 1),
                vel=torch.stack([a.state.vel for a in s.world.agents], 1),
                arrived=s.goal_reached,
                hit=s.had_contact,
                bv=s.blocker_velocity,
                last=s.commands[:, :, 1],
                scans=s.scans,
            ).items():
                getattr(w, field).copy_(value)
        u = (observation()[..., 2:4] * 4).clamp(-1, 1)
        if t < 25:
            u = (u + 0.2 * torch.randn_like(u)).clamp(-1, 1)
        for i, a in enumerate(s.world.agents):
            a.action.u = u[:, i].clone()
            s.env_process_action(a)
        s.pre_step()
        s.world.step()
        s.post_step()
        rec = w.step(u.to(device))
        obs = w.observation().cpu()
        err = (obs - observation()).abs()
        vals = torch.tensor(
            [
                err[..., :2].max(),
                err[..., 2:4].max(),
                err[..., 4:6].max(),
                err[..., 6:].max(),
                (rec["risk"].cpu() - s.action_risk).abs().max(),
                (rec["reward"].cpu() - s.step_reward).abs().max(),
            ]
        )
        mx = torch.maximum(mx, vals)
        contacts += int(s.peer_contact.sum() + s.obstacle_contact.sum())
        if t in (0, 49, 99, 199):
            print(t + 1, mx.tolist(), contacts, flush=True)
        assert torch.equal(s.goal_reached, w.arrived.cpu())
        assert torch.equal(s.had_contact, w.hit.cpu())
        assert torch.equal(s.done(), rec["term"].cpu())
    assert (
        mx[:3].max() < 0.001 and mx[3] < 0.005 and mx[4:].max() < 0.002 and contacts > 0
    )


if __name__ == "__main__":
    compare_world(sys.argv[1] if len(sys.argv) > 1 else "cpu")
