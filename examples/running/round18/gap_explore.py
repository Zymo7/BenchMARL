"""Isolated readout study. Never use the formal confirmation banks."""

import json
from torch import nn
from ..round16.data import past
from ..round16.train import load
from .interventions import recur

import sys
import torch
from . import repair as rp
from .repair import TRAIN, VAL, c, pool, jobs
from .verify import ROOT

X = ROOT / "G1读出探索"
CHECK = (180601, 180602)


def setup():
    rp.D = X
    c.CACHE = X / "cache"
    torch.set_num_threads(1)


def collect():
    rp.audit()
    j = (180001, 0, 6)
    print(c.run(j), flush=True)
    d, z = rp.data(j)
    assert z["raw"].isfinite().all() and not d["verifiable"][0].any()
    pool(c.run, jobs(TRAIN + VAL)[1:], 14)


if __name__ == "__main__" and sys.argv[1] == "collect":
    setup()
    collect()


def head(n):
    return nn.Sequential(
        nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )


def inputs(z, m):
    raw = z["raw"]
    base = z["base"]
    dist = z["dist"]
    read, _ = recur(z, m, "B", 0)
    rays = 1 - raw[..., 20:52]
    return readout(raw, base, dist, read, m, [rays, past(rays, 1), past(rays, 2)])


def readout(raw, base, dist, read, m, history):
    g = dist - 0.1 + 0.1 * base[..., 4]
    g0, sector = g.min(-1, keepdim=True)
    gb = (g + 0.1 * m.gain[4] * read).amin(-1, keepdim=True)
    risks = base[..., 8] - 25 * (dist - 0.12)
    risk = torch.stack([risks.amax(-1), (risks + 1.5 * m.gain[8] * read).amax(-1)], -1)
    rays = 1 - raw[..., 20:52]
    i = 4 * sector + rays.unflatten(-1, (8, 4)).argmin(-1).gather(-1, sector)
    angle = i * torch.pi / 16
    xy = raw[..., 16:20].unflatten(-1, (2, 2))
    u, v = xy.unbind(-1)
    center = rays.gather(-1, i)
    ix = (i + torch.arange(-3, 4)) % 32
    frames = [frame.gather(-1, ix) for frame in history]

    def scaled(x):
        return (x * 20).clamp(-3, 3)

    x = torch.cat(
        [
            center * 3,
            g0 * 3,
            scaled(g0 - center + 0.1),
            u * angle.cos() + v * angle.sin(),
            v * angle.cos() - u * angle.sin(),
            *[scaled(f - center) for f in frames],
            *[scaled(frames[k] - frames[k + 1]) for k in (0, 1)],
            raw[..., 52:60].gather(-1, sector),
            raw[..., 60:68].gather(-1, sector),
            raw[..., 68:76].gather(-1, sector),
            scaled(g.sort(-1).values[..., 1:2] - g0),
        ],
        -1,
    )
    mem = torch.cat([scaled(gb - g0), read.gather(-1, sector) * 5], -1)
    return x, mem, g0.squeeze(-1), gb.squeeze(-1), risk


def features(x, mem, mode):
    return torch.cat((x, mem if mode == "dynamic" else torch.zeros_like(mem)), -1)


@torch.no_grad()
def dataset(j):
    d, z = rp.data(j)
    x, h, g, b, _ = inputs(z, load("E2", j[1]))
    mask = z["mask"][..., 1]
    if j[0] in TRAIN:
        mask = mask & z["near"]
    else:
        t = torch.arange(len(x))[:, None]
        mask = mask & z["small"] & (t >= 32) & (t < 47)
    return [a[mask] for a in (x, h, g, b, z["gap"][..., 1], z["small"].float())]


def fit(s):
    tr = [dataset((b, s, c)) for b in TRAIN for c in (6, 7)]
    x, h, g, b, y, w = [torch.cat(p) for p in zip(*tr)]
    vx, vh, vg, vb, vy, _ = dataset((VAL[0], s, 6))
    result = {
        "n": len(vy),
        "train": len(y),
        "E0": float((vg.clamp(0, 0.5) - vy).abs().mean()),
        "B": float((vb.clamp(0, 0.5) - vy).abs().mean()),
    }
    for mode in ["dynamic", "static"]:
        torch.manual_seed(18600 + s)
        a = features(x, h, mode)
        av = features(vx, vh, mode)
        base, valid = (b, vb) if mode == "dynamic" else (g, vg)
        model = head(a.size(-1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        curve = []
        for e in range(10):
            for idx in torch.randperm(len(y)).split(1024):
                error = model(a[idx]).flatten() + (base[idx] - y[idx]) * 50
                loss = ((error.square() + 0.0025).sqrt() * (1 + 3 * w[idx])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                mae = float(
                    ((valid + 0.02 * model(av).flatten()).clamp(0, 0.5) - vy)
                    .abs()
                    .mean()
                )
                if not curve or mae < min(curve):
                    torch.save(model.state_dict(), X / f"{mode}-{s}.pt")
                curve.append(mae)
        result[mode] = min(curve)
        result[mode + "_curve"] = curve
    (X / f"val{s}.json").write_text(json.dumps(result, indent=2))
    return s, result


def validate():
    pool(fit, range(3), 3)
    rows = [json.loads((X / f"val{s}.json").read_text()) for s in range(3)]
    gain = 100 * (1 - sum(r["dynamic"] for r in rows) / sum(r["E0"] for r in rows))
    flag = gain >= 3 and all(r["dynamic"] < r["E0"] for r in rows)
    (X / "val.json").write_text(json.dumps(dict(gain=gain, proceed=flag)))
    print(gain, flag)


if __name__ == "__main__" and sys.argv[1] == "fit":
    setup()
    validate()
