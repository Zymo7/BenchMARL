"""Resample maps per bank with common weights across agents, arms and seeds."""

import json
import sys

import numpy as np

from .repair import pool
from .repair_metrics import CAL, NEW, D, arrays, save


def evaluate(job):
    stage, arm = job
    banks = CAL[1:] if stage == "old" else NEW
    draws = (
        np.random.default_rng(18401)
        .multinomial(256, [1 / 256] * 256, size=(10000, len(banks)))
        .reshape(10000, -1)
        .astype(np.int16)
    )
    cuts = json.loads((D / (stage + "_cuts.json")).read_text())
    metrics = []
    for s in range(3):
        d = arrays(banks, s, 6)
        js = [0, list(d["names"]).index(arm)]
        safe = d["safe"][:, js]
        scores = d["ev"][:, :, js]
        times = d["times"][:, :, None]
        cut = np.array(cuts[str(s)]["cuts"])[js]
        w = draws[:, d["ids"]].astype(float)
        denom = w.sum(1, keepdims=True)
        lead = w @ np.where(scores > cut, times, 0).max(1) / denom
        fixed = lead[:, 1] - lead[:, 0]
        names = list(d["gapnames"])
        g = (
            draws @ d["mae"][[0, names.index(arm)], 0].T / (draws @ d["n"][0])[:, None]
            if arm in names
            else np.ones_like(lead)
        )
        # Count safe peaks including ties ahead of each potential alert.
        order = np.argsort(-safe, axis=0)
        ranks = []
        ends = []
        for i in range(2):
            vals = -safe[order[:, i], i]
            ranks.append(np.searchsorted(vals, -scores[:, :, i], side="right"))
            ends.append(np.r_[0, np.flatnonzero(np.diff(vals)) + 1, len(vals)])
        matched = []
        for start in range(0, len(draws), 100):
            weights = draws[start : start + 100, d["sid"][:, 0]]
            cums = [
                np.pad(weights[:, idx].cumsum(1), ((0, 0), (1, 0))) for idx in order.T
            ]
            # Find the largest common attainable FP count, respecting repeated maps.
            budget = weights.sum(1)[:, None] * np.array([1, 2, 5, 10, 20]) // 100
            for i in range(len(weights)):
                seq = [c[i, e] for c, e in zip(cums, ends)]
                k = budget[i]
                while True:
                    both = np.minimum(
                        *[a[np.searchsorted(a, k, side="right") - 1] for a in seq]
                    )
                    if np.array_equal(k, both):
                        break
                    k = both
                budget[i] = k
            out = []
            for a in range(2):
                need = cums[a][:, ranks[a]]
                ms = np.where(
                    need[..., None] <= budget[:, None, None, :], times[None], 0
                ).max(2)
                out.append(
                    (ms * w[start : start + 100, :, None]).sum(1)
                    / denom[start : start + 100]
                )
            matched.append(out[1] - out[0])
        metrics.append(np.column_stack([g, fixed, np.concatenate(matched)]))
    avg = np.mean(metrics, 0)
    avg[:, 1] = 100 * (1 - avg[:, 1] / avg[:, 0])
    result = []
    for k, x in zip(["gain", "frozen", "1", "2", "5", "10", "20"], avg[:, 1:].T):
        if k == "gain" and arm not in names:
            continue
        lo, hi = np.percentile(x, [2.5, 97.5])
        result.append(dict(arm=arm, metric=k, lo=lo, hi=hi))
    (D / f"{stage}_{arm}_ci.json").write_text(json.dumps(result))
    return arm


if __name__ == "__main__":
    stage = sys.argv[1]
    arms = list(arrays(CAL[1:] if stage == "old" else NEW, 0, 6)["names"])[1:]
    pool(evaluate, [(stage, str(a)) for a in arms], 6)
    save(
        stage + "_ci.csv",
        [r for a in arms for r in json.loads((D / f"{stage}_{a}_ci.json").read_text())],
    )
