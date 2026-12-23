"""Actor-only CPU timings including periodic memory writes. No simulation or critic."""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from examples.running.evaluate_universal_navigation import act, load_actor


@torch.inference_mode()
def profile(run, agents, steps):
    net, meta = load_actor(run, agents)
    model = meta["model"]
    torch.manual_seed(127)
    observations = torch.randn(
        steps + 16, 1, agents, 6 + model["rays"] * model["history"]
    )
    state = {k: torch.zeros(1, agents, *v) for k, v in net.shapes.items()}
    elapsed = []
    for i, obs in enumerate(observations):
        start = time.perf_counter_ns()
        _, state = act(net, obs, state, i, 24, "normal")
        if i >= 16:
            elapsed.append((time.perf_counter_ns() - start) / 1000)
    times = torch.tensor(elapsed)
    params = sum(p.numel() for p in net.parameters())
    buffers = sum(p.numel() for p in net.buffers())
    scalars = sum(math.prod(v) for v in net.shapes.values())
    assert (params, scalars) == (meta["parameters"], meta["state_scalars"])
    return dict(
        model=model["kind"],
        agents=agents,
        parameters=params,
        buffer_scalars=buffers,
        recurrent_per_agent=scalars,
        history_per_agent=meta["scan_cache"],
        shared_fp32_bytes=4
        * (params + buffers + agents * (scalars + meta["scan_cache"])),
        samples=steps,
        p50_us=times.median().item(),
        p95_us=times.quantile(0.95).item(),
        mean_us=times.mean().item(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", type=int, default=200)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.steps < 4 or a.steps % 4:
        p.error("Sample whole four-step write periods")
    with a.output.open("x") as f:
        for run in a.runs:
            for agents in (1, 4, 16, 32):
                row = profile(run, agents, a.steps)
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
