"""Native VMAS paired first-contact replays with frozen Round 16 predictors."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import numpy as np
from benchmarl.environments.vmas._universal_navigation import EVENTS
from benchmarl.models.navigation_memory import sector_change
from ..round14.collision import CollisionRecorder, positions, clearances
from ..round15.evaluate import environment, actor_for
from ..round15.maps import generate, digest
from ..round16.collect import ONSET, STEPS
from ..round16.data import past
from ..round16.train import load, cache_base

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/16.5_等误报提前预警"
OUT = ROOT / "scores"
ARMS = ("E0", "E1", "E2", "E4", "recent")
CAL = (165101, 165102)
TEST = tuple(range(165201, 165205))


def jobs():
    for bank in CAL + TEST:
        groups = (
            [4, 5]
            + ([6, 7] if bank in TEST else [])
            + ([0, 1, 2, 3] if bank == TEST[0] else [])
        )
        for seed in range(3):
            for scene in groups:
                yield bank, seed, scene


def layout(bank, scene):
    m = (
        generate("test", seed=bank)
        .view(6, 256, 29)[scene - 2 if scene >= 6 else scene]
        .clone()
    )
    if scene >= 4:
        m[:, 26] = 0.60 + (m[:, 26] - 0.45) * (0.25 / 0.30)
    return m


class Recorder(CollisionRecorder):
    def __init__(self, s):
        super().__init__(s, continuous=True)
        self.who = torch.zeros((*self.first_agents.shape, 3), dtype=torch.bool)

    def observe(self, gaps, force, live, parked, step):
        result = super().observe(gaps, force, live, parked, step)
        rows = torch.where(self.when == step)[0]
        self.who[rows] = gaps[self.phase[rows], rows] <= self.s.contact_tolerance
        return result


def path(job):
    return OUT / ("%s-%s-%s.npz" % job)


@torch.inference_mode()
def run(job):
    torch.set_num_threads(1)
    bank, seed, scene = job
    file = path(job)
    if file.exists():
        return job, "cached"
    started = time.monotonic()
    m = layout(bank, scene)
    n = len(m)
    actor, h = actor_for("prefix", seed)
    s = environment(m)
    if scene >= 6:
        s.kind.fill_(EVENTS.index("reverse"))
        s.onset.fill_(ONSET)
    s.three_step_cost = 0.0
    recorder = Recorder(s)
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
    assert torch.equal(recorder.who.any(1), res["first"])
    assert torch.equal(recorder.who.any(2), res["first_agents"])
    raw = data.half().flatten(1, 2)
    first = res["first_time"]
    valid = labels[..., 0].bool() & (
        (first < 0)[None, :, None]
        | (torch.arange(STEPS)[:, None, None] < first[None, :, None])
    )
    dist = 1 - raw[..., 20:52].unflatten(-1, (8, 4)).amax(-1).float()
    d = dict(
        raw=raw,
        dist=dist,
        prev=past(dist, 1),
        prev2=past(dist, 2),
        prior=past(raw[..., 52:60], 1),
        lag=past(raw[..., :16], 3),
        valid=valid.flatten(1, 2),
    )
    # Only the five-step contact logit is needed, never feed labels to the predictor.
    from ..round16.model import decode
    from ..round16.data import slices, SEG
    from ..round16.train import BATCH

    cache_base(load("E0", seed), d)
    models = {a: load(a, seed) for a in ("E1", "E2", "E4")}
    scores = torch.zeros(STEPS, 4 * n, len(ARMS))
    for idx in torch.arange(4 * n).split(BATCH):
        states = {a: {} for a in ARMS}
        for j, b in enumerate(slices(d, idx)):
            for i, a in enumerate(ARMS):
                out = b["base"]
                if a != "E0":
                    model = models["E2" if a == "recent" else a]
                    out, states[a] = model(
                        b, out, states[a], "recent_only" if a == "recent" else "on"
                    )
                scores[j * SEG : j * SEG + len(out), idx, i] = decode(out, b["dist"])[
                    2
                ][..., 2]
    assert scores.isfinite().all()
    assert (
        valid.flatten(1, 2)
        == (torch.arange(STEPS)[:, None] < valid.flatten(1, 2).sum(0))
    ).all()
    stop = int(valid.sum(0).max())
    with file.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            scores=scores.view(STEPS, n, 4, -1)[:stop].numpy(),
            length=valid.sum(0).numpy(),
            near=(labels[:stop, ..., 1] <= 0.4).numpy(),
            first=first.numpy(),
            phase=res["first_phase"].numpy(),
            who=recorder.who.numpy(),
            duration=duration.numpy(),
            maps=digest(m),
            actor=h,
            job=job,
        )
    file.with_suffix(".part").replace(file)
    return job, round(time.monotonic() - started, 1), int((first > 0).sum())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "15"))) as pool:
        for r in pool.map(run, jobs()):
            print(time.ctime(), r, flush=True)
