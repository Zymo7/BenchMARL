"""Closed-loop native VMAS. Only local signals can affect an action."""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from benchmarl.environments.vmas._universal_navigation import EVENTS
from benchmarl.models.navigation_memory import sector_change
from ..round14.collision import positions, clearances
from ..round15.evaluate import environment, actor_for
from ..round16.model import decode
from ..round16.train import load
from ..round16_5.replay import Recorder, layout, digest, ONSET, STEPS, ROOT as PRIOR
from ..round16_5.events import thresholds, spans

ROOT = PRIOR.parent / "17_闭环减速干预"
OUT = ROOT / "runs"
TABLE = ROOT / "tables"
BANKS = tuple(range(170201, 170205))
SCENES = {"normal": (4, 5), "reverse": (6, 7), "fixed": (1, 3), "open": (0, 2)}
ARMS = ("C1", "C2", "C3")
MODES = ("matched", "frozen")


def group_for(scene):
    return next(k for k, v in SCENES.items() if scene in v)


def blocks():
    return [
        (bank, s, sc)
        for bank in BANKS
        for s in range(3)
        for sc in ([4, 5, 6, 7, 1, 3, 0, 2] if bank == BANKS[0] else [4, 5])
    ]


def file(block, arm="C0", mode="base"):
    return OUT / ("%d-%d-%d-%s-%s.npz" % (*block, arm, mode))


def write(name, rows):
    TABLE.mkdir(exist_ok=True, parents=True)
    with (TABLE / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (TABLE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def brake(u, v, engaged):
    speed = v.norm(dim=-1, keepdim=True)
    direction = v / speed.clamp_min(1e-8)
    strength = (
        (u * direction).sum(-1, keepdim=True) + (7.5 * speed).clamp_max(0.8)
    ).clamp(0, 1)
    return torch.where(engaged[..., None], (u - direction * strength).clamp(-1, 1), u)


def gate(clock, alarm, active):
    start = active & alarm & (clock == 0)
    clock = torch.where(start, 5, clock)
    return (clock - 1).clamp_min(0), start, (clock >= 4) & active


class Online:
    def __init__(self, seed, arm):
        self.base = load("E0", seed)
        self.model = load("E2", seed)
        self.arms = ARMS if arm == "C0" else (arm,)
        self.prev = self.prev2 = None
        self.states = {a: {} for a in self.arms}

    def step(self, raw):
        raw = raw.half().float().flatten(0, 1).unsqueeze(0)
        dist = 1 - raw[..., 20:52].unflatten(-1, (8, 4)).amax(-1)
        if self.prev is None:
            self.prev = self.prev2 = dist
        b = dict(raw=raw, dist=dist, prev=self.prev, prev2=self.prev2)
        self.prev2, self.prev = self.prev, dist
        base = self.base(b)
        out = []
        for a in self.arms:
            y = base
            if a != "C1":
                y, self.states[a] = self.model(
                    b, base, self.states[a], "recent_only" if a == "C3" else "on"
                )
            out.append(decode(y, dist)[2][..., 2].reshape(-1, 4))
        return torch.stack(out, -1)


@torch.inference_mode()
def simulate(job):
    torch.set_num_threads(1)
    block, arm, mode, cut = job
    bank, seed, scene = block
    path = file(block, arm, mode)
    if path.exists():
        with np.load(path) as old:
            assert old["threshold"] == cut
        return path.name, "reused"
    tic = time.monotonic()
    m = layout(bank, scene)
    actor, sha = actor_for("prefix", seed)
    fore = Online(seed, arm)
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
    pending = torch.zeros(n, 4, dtype=torch.bool)
    actions = torch.zeros(STEPS, n, 4, dtype=torch.int8)
    score = torch.zeros(STEPS, n, 4, len(fore.arms))
    near = torch.zeros(STEPS, n, 4, dtype=torch.bool)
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
        if arm == "C0":
            near[t] = (
                clearances(
                    positions(s.world.agents),
                    rec.fixed,
                    s.blocker.state.pos,
                    s.self_mask,
                ).amin(-1)
                <= 0.4
            )
        alert = value[..., 0] > cut
        if mode == "delay":
            alert, pending = pending, alert & active
        clock, start, engaged = gate(clock, alert, active)
        act = brake(u, obs[..., :2], engaged)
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
    if arm == "C0":
        assert not actions.any()
        data.update(near=near.numpy(), scores=score.numpy())
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".part").replace(path)
    return (
        path.name,
        round(time.monotonic() - tic, 2),
        r["outcome"].bincount(minlength=3).tolist(),
    )


def calibration():
    with (PRIOR / "tables/calibration.csv").open(encoding="utf-8-sig") as f:
        old = {
            (int(r["seed"]), r["arm"]): float(r["threshold"])
            for r in csv.DictReader(f)
            if int(r["pct"]) == 5
        }
    rows = []
    for label, scenes in SCENES.items():
        for seed in range(3):
            peaks = []
            for b in blocks():
                if b[1] != seed or b[2] not in scenes:
                    continue
                with np.load(file(b)) as z:
                    d = dict(z)
                for i, f in enumerate(d["first_time"]):
                    for a in range(4):
                        for lo, hi in spans(
                            d["near"][:, i, a], d["length"][i, a], f, d["duration"][i]
                        ):
                            peaks.append(d["scores"][lo:hi, i, a].max(0))
            x = np.stack(peaks)
            for mode, ts in [
                ("matched", thresholds(x, 5)),
                ("frozen", [old[seed, k] for k in ("E0", "E2", "recent")]),
            ]:
                for j, a in enumerate(ARMS):
                    fp = int((x[:, j] > ts[j]).sum())
                    rows.append(
                        dict(
                            group=label,
                            seed=seed,
                            mode=mode,
                            arm=a,
                            cut=ts[j],
                            safe=len(x),
                            fp=fp,
                            fpr=100 * fp / len(x),
                        )
                    )
    write("thresholds", rows)
    return {(r["group"], r["seed"], r["mode"], r["arm"]): float(r["cut"]) for r in rows}


def batch(pool, jobs):
    fut = [pool.submit(simulate, j) for j in jobs]
    for f in as_completed(fut):
        print(time.ctime(), f.result(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "26"))) as pool:
        batch(pool, [(b, "C0", "base", float("inf")) for b in blocks()])
        cuts = calibration()
        print("Thresholds locked", flush=True)
        batch(
            pool,
            [
                (b, a, mode, cuts[group_for(b[2]), b[1], mode, a])
                for mode in MODES
                for b in sorted(blocks(), key=lambda b: b[2] not in (4, 5))
                for a in ARMS
            ],
        )
