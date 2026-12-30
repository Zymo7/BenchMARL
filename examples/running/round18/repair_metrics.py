"""Locked decisions, with matched ranks separated from the CAL operating point."""

import csv
import json
import sys

import numpy as np

from ..round16_5.events import thresholds
from .interventions import path
from .repair import CAL, NEW, D


def save(name, rows):
    with (D / name).open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(j):
    with np.load(path(j)) as f:
        return dict(f)


def arrays(banks, s, c):
    ds = [read((b, s, c)) for b in banks]
    a = ds[0]
    assert all(np.array_equal(d["names"], a["names"]) for d in ds)
    for key in ("ids", "sid"):
        for i, d in enumerate(ds):
            d[key] += i * 256 if key == "ids" else np.array([i * 256, 0, 0, 0])
    return {
        k: (
            v
            if k in ("names", "gapnames")
            else np.concatenate([d[k] for d in ds], -1 if k in ("n", "mae") else 0)
        )
        for k, v in a.items()
    }


def metrics(stage):
    old = stage == "old"
    banks = CAL[1:] if old else NEW
    rows = []
    cuts = {}
    for s in range(3):
        safe = np.concatenate(
            [arrays(CAL[:1] if old else NEW, s, c)["safe"] for c in (4, 5)]
        )
        t = thresholds(safe, 5)
        cuts[s] = dict(
            cuts=t.tolist(), safe=len(safe), fp=int((safe[:, 0] > t[0]).sum())
        )
        for sc in (6, 7, 4, 5):
            d = arrays(banks, s, sc)
            names = list(d["names"])
            cuts[s]["names"] = names
            for mode, cut in [("frozen", t), ("matched", thresholds(d["safe"], 5))]:
                hit = d["ev"] > cut
                ms = np.where(hit, d["times"][..., None], 0).max(1)
                for i, a in enumerate(names):
                    g = list(d["gapnames"])
                    extra = {}
                    for wi, label in enumerate(
                        ["primary", "tick32", "tick33_36", "tick37_46", "late"]
                    ):
                        extra[label] = (
                            d["mae"][g.index(a), wi].sum() / d["n"][wi].sum()
                            if a in g
                            else np.nan
                        )
                    rows.append(
                        dict(
                            scene=sc,
                            mode=mode,
                            arm=a,
                            seed=s,
                            contacts=len(ms),
                            miss=int((~hit[:, :, i].any(1)).sum()),
                            lead=ms[:, i].mean(),
                            delta=(ms[:, i] - ms[:, 0]).mean(),
                            early=100 * hit[:, :3, i].any(1).mean(),
                            fpr=100 * (d["safe"][:, i] > cut[i]).mean(),
                            **extra,
                        )
                    )
    save(stage + "_seeds.csv", rows)
    (D / (stage + "_cuts.json")).write_text(json.dumps(cuts, indent=2))
    allrows = []
    modes = {}
    for sc in (6, 7, 4, 5):
        for mode in ("frozen", "matched"):
            by = {}
            for a in names:
                r = [
                    x
                    for x in rows
                    if x["scene"] == sc and x["arm"] == a and x["mode"] == mode
                ]
                vals = {
                    k: (sum if k in ("miss", "contacts") else np.mean)(
                        [x[k] for x in r]
                    )
                    for k in list(r[0])[4:]
                }
                by[a] = dict(scene=sc, mode=mode, arm=a, **vals)
                by[a]["gain"] = 100 * (1 - vals["primary"] / by["E0"]["primary"])
                by[a]["extra_miss"] = vals["miss"] - by["E0"]["miss"]
                allrows.append(by[a])
                if sc == 6:
                    print(
                        mode,
                        a,
                        "gain %.3f delta %.2f misses %+d early %.2f"
                        % (
                            by[a]["gain"],
                            vals["delta"],
                            by[a]["extra_miss"],
                            vals["early"],
                        ),
                    )
            if sc == 6:
                modes[mode] = by
    save(stage + "_summary.csv", allrows)
    x = modes["frozen"]
    if old:
        signal = [
            a
            for a in ["linear", "mlp", "radial", "comp"]
            if x[a]["delta"] >= 10 and x[a]["extra_miss"] <= 0
        ]
        recent = (
            x["recent"]["lead"] >= x["E2"]["lead"] - 2
            and x["recent"]["miss"] <= x["E2"]["miss"]
        )
        decision = dict(
            signal=signal, recent=bool(recent), proceed=bool(signal) or not recent
        )
    else:
        good = [
            a
            for a in ("B", "T", "D", "M", "R0.5", "R1.0", "R1.5")
            if x[a]["gain"] >= 3 and x[a]["delta"] >= 10 and x[a]["extra_miss"] <= 0
        ]
        winner = (
            min(good, key=lambda a: (-x[a]["delta"], x[a]["miss"])) if good else None
        )
        decision = dict(eligible=good, winner=winner, proceed=bool(good))
    print(decision)
    (D / (stage + "_decision.json")).write_text(json.dumps(decision, indent=2))


if __name__ == "__main__":
    metrics(sys.argv[1])
