"""Measure single-frame detection in clear space for uniformly spaced sub-beam offsets."""

import argparse
import csv
import math
from pathlib import Path

import torch
from benchmarl.environments import VmasTask


@torch.no_grad()
def sweep(samples):
    for rays in (16, 32, 64, 128):
        task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
        task.config.update(universal=True, layout="moving", rays=rays)
        env = task.get_env_fun(samples, True, 42, "cpu")()
        try:
            s = env.scenario
            env.reset()
            a = s.world.agents[0]
            a.set_pos(torch.zeros(samples, 2), None)
            for o in (*s.obstacles, *s.world.agents[1:]):
                o.set_pos(torch.full((samples, 2), 4.0), None)
            theta = (torch.arange(samples) + 0.5) * 2 * torch.pi / (samples * rays)
            direction = torch.stack((theta.cos(), theta.sin()), -1)
            for d in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
                s.blocker.set_pos(d * direction, None)
                detected = s.scan(a).amax(-1) > 0
                ideal = min(1.0, rays * math.asin(s.blocker.shape.radius / d) / math.pi)
                yield dict(
                    rays=rays,
                    distance=d,
                    samples=samples,
                    detected=int(detected.sum()),
                    miss=1 - detected.float().mean().item(),
                    ideal_miss=1 - ideal,
                )
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", type=int, default=512)
    args = p.parse_args()
    with args.output.open("x") as stream:
        for row in sweep(args.samples):
            if not stream.tell():
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
