"""Frozen E2 inference with alternative bounded action corrections."""

from ..round17c import run as prev
from ..round17c.run import side, steer, select
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
import numpy as np
from ..round17 import run as old
from ..round17.run import (
    STEPS,
    ONSET,
    EVENTS,
    Online,
    Recorder,
    layout,
    digest,
    actor_for,
    environment,
    sector_change,
    gate,
    brake,
)

ROOT = old.ROOT.parent / "17D_转向许可诊断"
OUT = ROOT / "runs"


NEW = (174201, 174202)
FRESH = prev.FRESH + NEW
ARMS = (*prev.ARMS, "D")


def blocks():
    return prev.blocks() + [(bank, seed, 4) for bank in NEW for seed in range(3)]


def file(block, arm):
    if block[0] not in NEW and arm != "D":
        return prev.file(tuple(block), arm)
    return OUT / ("%d-%d-%d-%s.npz" % (*block, arm))


def jobs():
    rows = old.read("thresholds")
    cuts = {
        (r["group"], int(r["seed"]), r["mode"]): float(r["cut"])
        for r in rows
        if r["arm"] == "C2"
    }
    for b in sorted(blocks(), key=lambda b: (b[2] != 4, b[2] != 5)):
        mode = "frozen" if b[0] in FRESH else "matched"
        for a in ARMS if b[0] in NEW else ["D"]:
            yield b, a, mode, cuts[old.group_for(b[2]), b[1], mode]


def permit(obs, rays, u, basic):
    decision = select(obs, rays, u, basic)
    return torch.where(decision != 0, side(obs, rays), 0.0)


@torch.inference_mode()
def simulate(job):
    torch.set_num_threads(1)
    block, arm, mode, cut = job
    bank, seed, scene = block
    path = file(block, arm)
    if path.exists():
        with np.load(path) as old:
            assert old["threshold"] == cut
        return path.name, "reused"
    tic = time.monotonic()
    m = layout(bank, scene)
    actor, sha = actor_for("prefix", seed)
    fore = Online(seed, arm if arm in ("C1", "C3") else "C2")
    n = len(m)
    s = environment(m)
    if scene >= 6:
        s.kind.fill_(EVENTS.index("reverse"))
        s.onset.fill_(ONSET)
    s.three_step_cost = 0.0
    rec = Recorder(s)
    hist = actor.initial(n)["history"]
    live = torch.ones(n, dtype=torch.bool)
    dur = torch.zeros(n, dtype=torch.long)
    clock = torch.zeros(n, 4, dtype=torch.long)
    sign = torch.ones(n, 4)
    turns = torch.zeros(STEPS, n, 4, dtype=torch.int8)
    actions = torch.zeros(STEPS, n, 4, dtype=torch.int8)
    score = torch.zeros(STEPS, n, 4, len(fore.arms))
    length = torch.zeros(n, 4, dtype=torch.long)
    for t in range(STEPS):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        reset = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        out, new, inputs = actor.encode(obs, hist, reset)
        x, active, _, _, risk = inputs
        u = out[..., :2].tanh()
        err, q = sector_change(
            obs[..., -64:-32],
            obs[..., -32:],
            hist[..., :2] - obs[..., 2:4],
            actor.directions,
        )
        ready = active & ~reset
        raw = torch.cat(
            (
                x,
                obs[..., :2],
                u,
                obs[..., -32:],
                new[..., 8:16],
                q * ready,
                ((err.abs() - 0.005) / 0.035).clamp(0, 1) * ready,
                risk,
            ),
            -1,
        )
        hist = new
        value = fore.step(raw)
        score[t] = value
        active = active.squeeze(-1) & live[:, None]
        length += active
        clock, start, engaged = gate(clock, value[..., 0] > cut, active)
        basic = brake(u, obs[..., :2], engaged)
        if arm == "A0":
            act = basic
        else:
            if arm in ("A1", "C1", "C3"):
                sign = torch.where(start, side(obs, actor.directions), sign)
            elif start.any():
                sign[start] = (permit if arm == "D" else select)(
                    obs[start], actor.directions, u[start], basic[start]
                )
            turn = steer(u, obs[..., :2], engaged, sign)
            act = torch.where((sign == 0)[..., None], basic, turn)
            turns[t] = sign.to(torch.int8) * (act != basic).any(-1)
            assert ((act - u).norm(dim=-1) <= (basic - u).norm(dim=-1) + 2e-6).all()
        actions[t] = start.byte() + 2 * engaged.byte() + 4 * (act != u).any(-1).byte()
        for i, a in enumerate(s.world.agents):
            a.action.u = act[:, i].clone()
            s.env_process_action(a)
        rec.advance(live, t + 1)
        dur += live.long()
        live &= ~s.done()
        if not live.any():
            break
    r = rec.result(~live)
    assert torch.isfinite(score).all()
    assert torch.equal(r["first"], rec.who.any(1))
    assert torch.equal(r["outcome"] == 1, r["first_time"] > 0)
    data = dict(
        block=block,
        arm=arm,
        mode=mode,
        threshold=cut,
        actor=sha,
        maps=digest(m),
        duration=dur.numpy(),
        length=length.numpy(),
        who=rec.who.numpy(),
        actions=actions.numpy(),
        **{
            k: r[k].numpy()
            for k in ["hits", "outcome", "first_time", "first_phase", "gap"]
        },
    )
    data["turns"] = turns.numpy()
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".part").replace(path)
    return (
        path.name,
        round(time.monotonic() - tic, 2),
        r["outcome"].bincount(minlength=3).tolist(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "30"))) as pool:
        for f in as_completed([pool.submit(simulate, j) for j in jobs()]):
            print(time.ctime(), f.result(), flush=True)
