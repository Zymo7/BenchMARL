"""Local 77-feature probes, train-only supervision, held-out checkpoint selection."""

import csv

import torch
from torch import nn

from ..round16.data import past
from .repair import TRAIN, VAL, D, c, data, pool

ARMS = ("linear", "mlp", "zero", "radial", "comp", "sector")


def motion(x, cut):
    rays = x[..., 20:52]
    old = past(rays, 1)
    diff = old - rays
    valid = (old > 0) & (rays > 0) & (diff.abs() <= cut)
    valid[0] = False
    # Nearest matched return along the same beam, per sector.
    idx = rays.masked_fill(~valid, -1).unflatten(-1, (8, 4)).argmax(-1, keepdim=True)

    def select(t):
        return t.unflatten(-1, (8, 4)).gather(-1, idx).squeeze(-1)

    matched = select(valid)
    v = select(diff) * 10 * matched
    theta = torch.arange(32) * torch.pi / 16
    comp = v + select(x[..., 16:18] @ torch.stack((theta.cos(), theta.sin()))) * matched
    return v, comp, matched


def inputs(d, z, cut):
    x = z["raw"]
    v, h, _ = motion(x, cut)
    pos = d["blocker"][:, :, None, :2] - d["pos"]
    j = (
        (torch.atan2(pos[..., 1], pos[..., 0]) * 16 / torch.pi).round().long() % 32 // 4
    ).flatten(1, 2)
    special = torch.zeros_like(v).scatter_(
        -1, j[..., None], (1 - z["dist"]).gather(-1, j[..., None])
    )
    return torch.cat((x, v, h, special), -1)


def features(x, a):
    raw = x[..., :77]
    if a in ("linear", "mlp"):
        return raw
    start = {"zero": 77, "radial": 77, "comp": 85, "sector": 93}[a]
    extra = x[..., start : start + 8]
    return torch.cat((raw, extra if a != "zero" else torch.zeros_like(extra)), -1)


def net(a):
    if a == "linear":
        return nn.Linear(77, 9)
    return nn.Sequential(
        nn.Linear(77 if a == "mlp" else 85, 32), nn.SiLU(), nn.Linear(32, 9)
    )


def cutoff(s):
    d = torch.load(D / "cache" / c.path((180101, s, 6)).name, weights_only=True)
    x = d["features"][..., 20:52].float()
    ok = (x[1:] > 0) & (x[:-1] > 0) & d["verifiable"][1:, ..., None]
    return torch.quantile((x[1:] - x[:-1]).abs()[ok], 0.9).item()


def samples(banks, s, cut):
    rows = []
    for b in banks:
        for sc in (6, 7):
            d, z = data((b, s, sc))
            mask = z["mask"][..., 2]
            pred = (z["dist"] + 0.1 * z["base"][..., 0]).clamp(0, 1)
            y = ((z["radar"][..., 0] - pred) * 10).clamp(-2, 2)
            rows.append(
                torch.cat(
                    [
                        inputs(d, z, cut)[mask],
                        z["echo_mask"][..., 0][mask][:, None],
                        y[mask],
                        (z["gap"][..., 2][mask] <= 0.005).float()[:, None],
                    ],
                    1,
                )
            )
            del d, z
    return torch.cat(rows)


def fit(s):
    cut = cutoff(s)
    tr = samples(TRAIN, s, cut)
    va = samples(VAL, s, cut)
    print("ready", s, len(tr), len(va), cut, flush=True)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
    for a in ARMS:
        torch.manual_seed(18000 + s)
        neta = net(a)
        opt = torch.optim.Adam(neta.parameters(), lr=0.003)
        best = float("inf")
        x, y = features(tr, a), features(va, a)
        rng = torch.Generator().manual_seed(18042 + s)
        with (D / "valid_models" / f"{a}-{s}.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "risk_loss", "echo_mae"])
            for epoch in range(1, 11):
                for idx in torch.randperm(len(tr), generator=rng).split(2048):
                    out = neta(x[idx])
                    total_loss = loss(
                        out[:, 8], tr[idx, -1]
                    ) + nn.functional.smooth_l1_loss(
                        out[:, :8], tr[idx, -9:-1], beta=0.1, reduction="none"
                    ).mul(tr[idx, -10:-9]).sum() / (8 * tr[idx, -10].sum().clamp_min(1))
                    opt.zero_grad()
                    total_loss.backward()
                    opt.step()
                with torch.no_grad():
                    o = neta(y)
                    score = loss(o[:, 8], va[:, -1]).item()
                    w.writerow(
                        [
                            epoch,
                            score,
                            (o[:, :8] - va[:, -9:-1])
                            .abs()[va[:, -10].bool()]
                            .mean()
                            .item(),
                        ]
                    )
                    if score < best:
                        best = score
                        torch.save(
                            dict(state=neta.state_dict(), epoch=epoch, cut=cut),
                            D / "valid_models" / f"{a}-{s}.pt",
                        )
        print(s, a, best, flush=True)
    return s


if __name__ == "__main__":
    torch.set_num_threads(1)
    pool(fit, list(range(3)), 3)
