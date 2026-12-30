"""Native VMAS replays of a frozen P3. No predictor controls the trajectories."""

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from benchmarl.environments.vmas._universal_navigation import EVENTS
from benchmarl.models.navigation_memory import sector_change
from ..round14.collision import CollisionRecorder, positions, clearances
from ..round15.evaluate import environment, actor_for
from ..round15.maps import ROOT as PREVIOUS, generate, digest

ROOT = PREVIOUS.parent / "16_预测误差与环境记忆"
CACHE = ROOT / "trajectories"
SPLITS = {
    "train": (161001, 192),
    "val": (162107, 48),
    "test": (162909, 128),
    "reverse": (162909, 128),
}
ONSET = 32
STEPS = 200


def layout(split):
    seed, n = SPLITS[split]
    m = generate("test", seed=seed).view(6, 256, 29)[:, :n].clone()
    # Normal velocities on the train and validation banks, faster on the holdout.
    m[4:, :, 26] = (0.60 if split in ("test", "reverse") else 0.30) + (
        m[4:, :, 26] - 0.45
    ) * (0.25 / 0.30)
    if split == "reverse":
        m = m[4:]
    return m.flatten(0, 1)


def cache_file(split, seed, chunk):
    return CACHE / f"{split}-{seed}-{chunk}.pt"


def parts(split):
    return {"train": 4, "val": 1, "test": 3, "reverse": 1}[split]


@torch.inference_mode()
def collect(job):
    split, seed, chunk = job
    m = layout(split).chunk(parts(split))[chunk].clone()
    n = len(m)
    path = cache_file(*job)
    if path.exists():
        return "cached", job
    started = time.monotonic()
    actor, h = actor_for("prefix", seed)
    s = environment(m)
    if split == "reverse":
        s.kind.fill_(EVENTS.index("reverse"))
        s.onset.fill_(ONSET)
    s.three_step_cost = 0.0
    recorder = CollisionRecorder(s, continuous=True)
    hist = actor.initial(n)["history"]
    data = torch.zeros(STEPS, n, 4, 16 + 4 + 32 + 8 + 8 + 8 + 1)
    labels = torch.zeros(STEPS, n, 4, 5)
    live = torch.ones(n, dtype=torch.bool)
    duration = torch.zeros(n, dtype=torch.long)
    for t in range(STEPS):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        reset = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        out, new, inputs = actor.encode(obs, hist, reset)
        x, active, _, _, risk = inputs
        action = out[..., :2].tanh()
        err, quality = sector_change(
            obs[..., -64:-32],
            obs[..., -32:],
            hist[..., :2] - obs[..., 2:4],
            actor.directions,
        )
        ready = active & ~reset
        novelty = ((err.abs() - 0.005) / 0.035).clamp(0, 1) * ready
        data[t] = torch.cat(
            (
                x,
                obs[..., :2],
                action,
                obs[..., -32:],
                new[..., 8:16],
                quality * ready,
                novelty,
                risk,
            ),
            -1,
        )
        hist = new
        actual = clearances(
            positions(s.world.agents), recorder.fixed, s.blocker.state.pos, s.self_mask
        )
        alive = live[:, None] & ~s.goal_reached
        assert torch.equal(active.squeeze(-1) & live[:, None], alive)
        for i, a in enumerate(s.world.agents):
            a.action.u = action[:, i].clone()
            s.env_process_action(a)
        gap, _ = recorder.advance(live, t + 1)
        labels[t] = torch.stack(
            (
                alive,
                actual.amin(-1),
                actual[..., 2],
                gap,
                live[:, None].expand_as(alive),
            ),
            -1,
        )
        duration += live.long()
        live &= ~s.done()
        if not live.any():
            break
    res = recorder.result(~live)
    assert torch.isfinite(data).all() and torch.isfinite(labels).all()
    assert torch.equal(
        (
            labels[..., 3].masked_fill(labels[..., 4] == 0, torch.inf).amin((0, 2))
            <= 0.005
        ),
        res["outcome"] == 1,
    )
    raw = dict(
        features=data.half(),
        labels=labels,
        duration=duration,
        first=res["first_time"],
        outcome=res["outcome"],
        job=job,
        model=h,
        maps=digest(m),
    )
    torch.save(raw, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    return (
        job,
        n,
        round(time.monotonic() - started, 1),
        res["outcome"].bincount(minlength=3).tolist(),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def jobs():
    return [(sp, s, j) for sp in SPLITS for j in range(parts(sp)) for s in range(3)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "18"))) as pool:
        for r in pool.map(collect, jobs()):
            print(time.ctime(), r, flush=True)
