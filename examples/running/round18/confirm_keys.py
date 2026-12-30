"""Supplementary constant-key controls, separate from all five gates."""

import torch
import numpy as np
from .confirm18 import Y, BANK, path, rp, setup, pool, load, events, recur
from .gap_step import GapRisk
from . import repair_metrics as mt, confirm_stats as stats
from ..round16_5.events import thresholds


def file(j):
    return Y / ("keys-%d-%d-%d.npz" % j)


@torch.inference_mode()
def run(j):
    _, s, sc = j
    d, z = rp.data(j)
    m = load("E2", s)
    base = z["base"][..., 8] - 25 * (z["dist"] - 0.12)

    def alarm(v):
        return (base + 1.5 * m.gain[8] * v).amax(-1)

    b, _ = recur(z, m, "B", 0)
    scores = {
        "E0": base.amax(-1),
        "dynamic": alarm(b),
        "B": (base + m.gain[8] * b).amax(-1),
        "reverseWrite": alarm(recur(z, m, "S", 0)[0]),
    }
    m.key.weight.zero_()
    m.key.bias.fill_(1.0)
    flat = recur(z, m, "B", 0)[0]
    scores["flat"] = alarm(flat)
    m.key.bias[1:] = 0
    scores["axis"] = alarm(recur(z, m, "B", 0)[0])
    if j[0] == BANK[0]:
        # Independent eight-scalar recurrence for the uniform constant key.
        state = None
        model = GapRisk(s)
        read = torch.zeros_like(flat[0])
        forecast = z["dist"][0]
        for t in range(80):
            row = z["raw"][t]
            gap, logit, state = model.step(row[:64], state)
            torch.testing.assert_close(
                logit, scores["dynamic"][t, :64], rtol=1e-5, atol=1e-5
            )
            dist = z["dist"][t]
            e = ((dist - forecast) / 0.1).clamp(-2, 2)
            q = row[:, 60:68]
            ctx = torch.stack((e.abs(), dist, q, row[:, 68:76], row[:, 52:60]), -1)
            k, a = (m.gates(ctx) + m.bias).sigmoid().unbind(-1)
            inc = a * (q > 0) * e
            read = k * read * (1 - inc.abs() / 4) + inc
            forecast = (dist + 0.1 * (z["base"][t, ..., 0] + m.gain[0] * read)).clamp(
                0, 1
            )
            torch.testing.assert_close(read, flat[t], atol=1e-5, rtol=1e-5)
    ev = events(d, z, torch.stack(list(scores.values()), -1).numpy(), sc)
    with np.load(path(j)) as orig:
        for key in ("ev", "safe"):
            np.testing.assert_array_equal(ev[key][..., :2], orig[key][..., :2])
        for key in ("ids", "times", "sid"):
            np.testing.assert_array_equal(ev[key], orig[key])
    np.savez_compressed(file(j), names=list(scores), gapnames=[], **ev)
    return j


def report():
    mt.path = file
    mt.D = Y
    stats.path = file
    rows = []
    for s in range(3):
        d = mt.arrays(BANK, s, 6)
        t = thresholds(d["safe"], 5)
        ms = np.where(d["ev"] > t, d["times"][..., None], 0).max(1)
        for i, a in enumerate(d["names"]):
            rows.append(
                dict(
                    seed=s,
                    arm=a,
                    lead=ms[:, i].mean(),
                    delta=(ms[:, i] - ms[:, 0]).mean(),
                    miss=int((ms[:, i] == 0).sum()),
                    fpr=100 * (d["safe"][:, i] > t[i]).mean(),
                )
            )
    mt.save("keys.csv", rows)
    pool(stats.lead_pair, ["flat", "axis", "reverseWrite"], 3)


if __name__ == "__main__":
    setup()
    seq = [(b, s, 6) for b in BANK for s in range(3)]
    print(run(seq[0]), flush=True)
    pool(run, seq[1:], 7)
    report()
