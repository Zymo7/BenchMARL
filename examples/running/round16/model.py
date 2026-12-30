"""Five predictors, all using the same local P3 and sensor history."""

import torch
from torch import nn
from benchmarl.models.navigation_memory import Association
from .data import local

ARMS = ("E0", "E1", "E2", "E3", "E4")


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 9)
        )

    def forward(self, d):
        return self.net(local(d))


class Residual(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        # One-step echo, 3/5-step echoes, three gaps and three logits.
        self.gain = nn.Parameter(
            torch.tensor([1.0, 1.5, 2.0, 0.5, 1.0, 1.5, -1.0, -2.0, -3.0])
        )
        if kind == "E1":
            self.bank = Association("E", "101")
            self.bank.half = 4
        elif kind == "E2":
            self.key = nn.Linear(16, 16)
            self.gates = nn.Sequential(nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 2))
            self.bias = nn.Parameter(torch.tensor([1.8, -1.0]))
        elif kind == "E3":
            self.gru = nn.GRU(16, 4)
            self.proj = nn.Linear(4, 8)
        elif kind == "E4":
            self.net = nn.Sequential(nn.Linear(32, 9), nn.SiLU(), nn.Linear(9, 1))
            self.scale = nn.Parameter(torch.ones(()))
        else:
            raise ValueError(kind)

    def forward(self, d, base, state, mode="on"):
        x = d["raw"][..., :16]
        b = x.shape[1]
        if mode == "off":
            return base, {}
        if self.kind == "E4":
            z = self.net(local(d)).squeeze(-1) * self.scale
            new = {}
        elif self.kind == "E3":
            hidden, h = self.gru(x, state.get("h"))
            z = self.proj(hidden)
            new = {"h": h}
        elif self.kind == "E1":
            w = state.get("w", x.new_zeros(b, 16, 8))
            count = state.get("count", x.new_zeros(b, 8))
            result = []
            for i, raw in enumerate(d["raw"].unbind()):
                q, quality, novelty = raw[:, 52:60], raw[:, 60:68], raw[:, 68:76]
                valid = quality > 0
                key = d["lag"][i] if state or i >= 3 else x[i]
                w, count, value = self.bank(
                    x[i],
                    w,
                    count,
                    key,
                    x[i],
                    q,
                    d["prior"][i],
                    novelty,
                    quality,
                    1 - d["dist"][i],
                    valid,
                    valid,
                    {},
                    None,
                )
                result.append(value * raw[:, 76:77])
            z = torch.stack(result)
            new = {"w": w, "count": count}
        else:
            z, new = self.delta(d, base, state, mode)
        return base + z.unsqueeze(-1) * self.gain, new

    def delta(self, d, base, state, mode):
        # Current distances are observable. No supervisor labels, collision
        # flags, future returns or trajectory lengths enter this recurrence.
        raw = d["raw"]
        x = raw[..., :16]
        keys = nn.functional.normalize(self.key(x).tanh(), dim=-1, eps=1e-4)
        w = state.get("w", x.new_zeros(x.shape[1], 16, 8))
        prior = state.get("key", torch.zeros_like(keys[0]))
        prev = state.get("forecast", d["dist"][0])
        result = []
        for i, key in enumerate(keys.unbind()):
            dist = d["dist"][i]
            err = ((dist - prev) / 0.1).clamp(-2.0, 2.0)
            context = torch.stack(
                (err.abs(), dist, raw[i, :, 60:68], raw[i, :, 68:76], raw[i, :, 52:60]),
                -1,
            )
            keep, rate = (self.gates(context) + self.bias).sigmoid().unbind(-1)
            if mode == "freeze":
                rate = torch.zeros_like(rate)
            elif mode == "shuffle":
                err = err.roll(3, -1)
            elif mode == "recent_only":
                # Diagnostic only. Remove both paths from older writes: the
                # retained matrix and the correction inside the prior forecast.
                keep = torch.zeros_like(keep)
            # The normalized key is the one that emitted the matured prediction.
            w = keep.unsqueeze(-2) * w + prior.unsqueeze(-1) * (rate * err).unsqueeze(
                -2
            )
            r = (w * key.unsqueeze(-1)).sum(-2)
            result.append(r)
            correction = 0.0 if mode == "recent_only" else self.gain[0] * r
            prev = (dist + 0.1 * (base[i, ..., 0] + correction)).clamp(0.0, 1.0)
            prior = key
        return torch.stack(result), dict(w=w, key=prior, forecast=prev)


def decode(out, dist):
    radar = dist[..., None] + 0.1 * out[..., :3]
    gap = (dist[..., None] - 0.1 + 0.1 * out[..., 3:6]).amin(-2)
    logits = (out[..., 6:9] - 25 * (dist[..., None] - 0.12)).amax(-2)
    return radar, gap, logits


def loss(out, d):
    radar, gap, logits = decode(out, d["dist"])
    mg = d["mask"].float()
    mr = d["echo_mask"].unsqueeze(-2).float()
    # Supervision covers all returns but prioritizes nonempty sectors.
    wr = mr * (0.1 + ((d["dist"].unsqueeze(-1) < 0.999) | (d["radar"] < 0.999)).float())
    wg = mg * (0.1 + d["near"].float().unsqueeze(-1))
    err = nn.functional.smooth_l1_loss
    a = err(radar * 10, d["radar"] * 10, reduction="none", beta=0.1)
    b = err(gap.clamp_max(0.5) * 20, d["gap"] * 20, reduction="none", beta=0.15)
    c = nn.functional.binary_cross_entropy_with_logits(
        logits,
        (d["gap"] <= 0.005).float(),
        pos_weight=out.new_tensor(5.0),
        reduction="none",
    )
    return (a * wr).sum() / wr.sum().clamp_min(1) + (
        (b + 0.3 * c) * wg
    ).sum() / wg.sum().clamp_min(1)
