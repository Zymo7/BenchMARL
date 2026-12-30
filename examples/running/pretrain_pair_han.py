"""Supervised base-policy initialization from a trained R4 MLP, using training starts only."""

import argparse
from pathlib import Path
import tempfile
import torch
from torch import nn
from benchmarl.experiment import Experiment


@torch.no_grad()
def collect(checkpoint, output):
    with tempfile.TemporaryDirectory() as tmp:
        exp = Experiment.reload_from_file(
            str(checkpoint), {"save_folder": tmp, "evaluation_episodes": 32}
        )
        samples = []
        try:
            actor = exp.group_policies["agents"]
            env = exp.test_env
            env.set_seed(37119)
            rng = torch.Generator().manual_seed(37119)
            for layout in ("gate", "blocked"):
                env.scenario.set_layout(layout)
                td = env.reset()
                for _ in range(200):
                    dist = actor.get_dist(td)
                    samples.append(
                        (
                            td["agents", "observation"].clone(),
                            td["agents", "logits"].clone(),
                        )
                    )
                    action = dist.deterministic_sample
                    std = torch.linspace(0, 0.45, 32)[:, None, None]
                    td["agents", "action"] = (
                        action + torch.randn(action.shape, generator=rng) * std
                    ).clamp(-1, 1)
                    _, td = env.step_and_maybe_reset(td)
        finally:
            exp.close()
    x, y = [torch.stack(v).reshape(-1, v[0].shape[-1]) for v in zip(*samples)]
    print(x.shape, y.shape, y.std(0))
    torch.save(dict(x=x, y=y, teacher=str(checkpoint)), output)


def initialize(net, path, seed, steps=3000):
    data = torch.load(path, map_location="cpu", weights_only=True)
    x, y = data["x"], data["y"]
    rng = torch.Generator().manual_seed(seed)
    base = nn.Sequential(net.encoder, nn.Tanh(), net.action_head)
    optimizer = torch.optim.Adam(base.parameters(), lr=0.005)
    for i in range(steps):
        idx = torch.randint(len(x), (256,), generator=rng)
        loss = (base(x[idx]) - y[idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()
    with torch.no_grad():
        print("Distillation RMSE", (base(x) - y).square().mean(0).sqrt().tolist())
    return base


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    collect(a.checkpoint, a.output)
