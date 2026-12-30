"""Unmodified P3 control and substep recording from round16_5.replay."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from benchmarl.environments.vmas._universal_navigation import EVENTS
from benchmarl.models.navigation_memory import sector_change

from ..round14.collision import clearances, positions
from ..round15.evaluate import actor_for, environment
from ..round16_5.replay import Recorder, digest, layout
from .events import BANKS, ONSET, STEPS, TRAIN, VAL, post_reverse
from .verify import CACHE, audit


def setup(m, scene):
    assert scene in (4, 5, 6, 7)
    s = environment(m)
    if scene >= 6:
        s.kind.fill_(EVENTS.index("reverse"))
        s.onset.fill_(ONSET)
    s.three_step_cost = 0.0
    return s


def path(job):
    return CACHE / ("%d-%d-%d.pt" % job)


@torch.inference_mode()
def run(job):
    bank, seed, scene = job
    file = path(job)
    if file.exists():
        return job, "cached"
    started = time.monotonic()
    m = layout(bank, scene)
    n = len(m)
    actor, h = actor_for("prefix", seed)
    s = setup(m, scene)
    truth = torch.zeros(STEPS, n, 4)
    pos = torch.zeros(STEPS, n, 4, 2)
    recorder = Recorder(s)
    hist = actor.initial(n)["history"]
    data = torch.zeros(STEPS, n, 4, 16 + 4 + 32 + 8 + 8 + 8 + 1)
    labels = torch.zeros(STEPS, n, 4, 5)
    live = torch.ones(n, dtype=torch.bool)
    duration = torch.zeros(n, dtype=torch.long)
    for t in range(STEPS):
        truth[t] = torch.cat((s.blocker.state.pos, s.blocker_velocity), -1)
        pos[t] = positions(s.world.agents)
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

    valid = labels[..., 0].bool()
    verifiable = valid & valid.roll(1, 0)
    verifiable[0] = False
    raw = dict(
        job=job,
        features=data.half(),
        labels=labels,
        duration=duration,
        first=res["first_time"],
        phase=res["first_phase"],
        who=recorder.who,
        outcome=res["outcome"],
        maps=digest(m),
        model=h,
        blocker=truth,
        pos=pos,
        post_reverse=post_reverse(scene),
        verifiable=verifiable,
        kind=int(s.kind[0]),
        onset=int(s.onset[0]),
    )
    torch.save(raw, file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    return (
        job,
        round(time.monotonic() - started, 2),
        res["outcome"].bincount(minlength=3).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--banks", default=",".join(map(str, BANKS)))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True)
    audit()
    jobs = [
        (b, s, sc)
        for b in map(int, args.banks.split(","))
        for s in range(3)
        for sc in ((6, 7) if b in TRAIN + VAL else (6, 7, 4, 5))
    ]
    assert all(b in BANKS for b, _, _ in jobs)
    if args.smoke:
        print(run(jobs[0]))
    else:
        with ProcessPoolExecutor(int(os.getenv("WORKERS", "10"))) as pool:
            for f in as_completed(pool.submit(run, j) for j in jobs):
                print(time.ctime(), f.result(), flush=True)
