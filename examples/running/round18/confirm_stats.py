"""Decision and paired uncertainty for the locked independent confirmation."""

import json
import numpy as np
from .confirm18 import Y, D, BANK, path, GRID, WINDOWS, pool, ROOT
from . import repair_metrics as mt
from ..round16_5.events import thresholds


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def draws():
    return (
        np.random.default_rng(18401)
        .multinomial(256, [1 / 256] * 256, size=(10000, len(BANK)))
        .reshape(10000, -1)
        .astype(np.int16)
    )


def fixed(s):
    q = json.loads((D / "new_cuts.json").read_text())[str(s)]
    return np.array([q["cuts"][q["names"].index(a)] for a in ("E0", "R1.5", "B")])


def gaps():
    rows = []
    pairs = []
    for sc in (6, 7, 4, 5):
        ds = [mt.arrays(BANK, s, sc) for s in range(3)]
        names = list(ds[0]["gapnames"])
        vals = np.stack([d["mae"].sum(-1) / d["n"].sum(-1) for d in ds])
        for i, a in enumerate(names):
            for s, v in enumerate(vals):
                rows.append(dict(scene=sc, seed=s, arm=a, **dict(zip(WINDOWS, v[i]))))
        if sc != 6:
            continue
        w = draws().astype(float)

        def state(k):
            return np.mean(
                [(w @ d["mae"][:, k].T) / (w @ d["n"][k])[:, None] for d in ds], 0
            )

        sample = state(0)
        mean = vals.mean(0)
        for a, b in [(x, "E0") for x in names[1:]] + [
            ("dynamic", "static"),
            ("dynamic", "off"),
            ("D0", "R0"),
            ("D8", "R0"),
            ("C_abc", "R0"),
        ]:
            i, j = names.index(a), names.index(b)
            lo, hi = interval(100 * (1 - sample[:, i] / sample[:, j]))
            pairs.append(
                dict(
                    arm=a,
                    ref=b,
                    gain=100 * (1 - mean[i, 0] / mean[j, 0]),
                    lo=lo,
                    hi=hi,
                    **{
                        f"seed{s}": 100 * (1 - v[i, 0] / v[j, 0])
                        for s, v in enumerate(vals)
                    },
                    **{
                        k: 100 * (1 - mean[i, n] / mean[j, n])
                        for n, k in enumerate(WINDOWS)
                        if n
                    },
                )
            )
        late = state(1)
        ix = names.index("dynamic")
        print(
            "main-late pp CI",
            interval(100 * (late[:, ix] / late[:, 0] - sample[:, ix] / sample[:, 0])),
            flush=True,
        )
    mt.save("mae.csv", rows)
    mt.save("paired.csv", pairs)
    return {(r["arm"], r["ref"]): r for r in pairs}


def alarms():
    rows = []
    summary = []
    for sc in (6, 7, 4, 5):
        for s in range(3):
            d = mt.arrays(BANK, s, sc)
            for mode, t in [("fixed", fixed(s)), ("matched", thresholds(d["safe"], 5))]:
                hit = d["ev"][:, :, : len(t)] > t
                ms = np.where(hit, d["times"][..., None], 0).max(1)
                for i, a in enumerate(d["names"][: len(t)]):
                    rows.append(
                        dict(
                            scene=sc,
                            seed=s,
                            mode=mode,
                            arm=a,
                            contacts=len(ms),
                            miss=int((ms[:, i] == 0).sum()),
                            lead=ms[:, i].mean(),
                            delta=(ms[:, i] - ms[:, 0]).mean(),
                            early=100 * hit[:, :3, i].any(1).mean(),
                            safe=len(d["safe"]),
                            fp=int((d["safe"][:, i] > t[i]).sum()),
                            fpr=100 * (d["safe"][:, i] > t[i]).mean(),
                            threshold=t[i],
                            recovered=int(((ms[:, 0] == 0) & (ms[:, i] > 0)).sum()),
                            lost=int(((ms[:, 0] > 0) & (ms[:, i] == 0)).sum()),
                        )
                    )
        for mode in ("fixed", "matched"):
            for a in d["names"]:
                rr = [
                    r
                    for r in rows
                    if r["scene"] == sc and r["mode"] == mode and r["arm"] == a
                ]
                if not rr:
                    continue
                assert len(rr) == 3
                summary.append(
                    dict(
                        scene=sc,
                        mode=mode,
                        arm=a,
                        **{
                            k: (
                                sum
                                if k
                                in (
                                    "contacts",
                                    "miss",
                                    "safe",
                                    "fp",
                                    "recovered",
                                    "lost",
                                )
                                else np.mean
                            )([r[k] for r in rr])
                            for k in list(rr[0])[4:]
                            if k != "threshold"
                        },
                    )
                )
    mt.save("lead_seeds.csv", rows)
    mt.save("lead.csv", summary)
    return summary[1]["delta"]


def decide(p, lead):
    def gain(a):
        return p[a, "E0"]["gain"]

    r = p["dynamic", "E0"]
    grid = [gain(f"M0_{x:g}") for x in GRID]
    m = json.loads((ROOT / "selection.json").read_text())["selected"]["M4"]
    assert m == "M4_0.3"
    gates = [
        r["gain"] >= 3
        and min(r[f"seed{i}"] for i in range(3)) > 0
        and r["lo"] > 0
        and r["gain"] > r["late"],
        gain("D5") <= 0 and p["D0", "R0"]["hi"] < 0,
        min(abs(np.diff(grid))) < 0.5 and gain(m) - gain("R0") >= -0.5,
        lead >= 10,
        p["C_abc", "R0"]["lo"] <= 0,
    ]
    result = {f"G1.{i + 1}": bool(x) for i, x in enumerate(gates)}
    result.update(G1=all(gates), G2="eligible" if all(gates) else "NOT_RUN")
    (Y / "decision.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def lead_pair(arm):
    # Pairwise common attainable counts after resampling whole maps.
    mt.path = path
    w = draws()
    by_seed = []
    for s in range(3):
        d = mt.arrays(BANK, s, 6)
        a = list(d["names"]).index(arm)
        js = [1, a]
        safe = d["safe"][:, js]
        ev = d["ev"][:, :, js]
        times = d["times"][:, :, None]
        event_w = w[:, d["ids"]].astype(float)
        den = event_w.sum(1)
        order = np.argsort(-safe, axis=0)
        ends = []
        ranks = []
        for i, idx in enumerate(order.T):
            vals = -safe[idx, i]
            ends.append(np.r_[0, np.flatnonzero(np.diff(vals)) + 1, len(idx)])
            ranks.append(np.searchsorted(vals, -ev[:, :, i], side="right"))
        matched = []
        for first in range(0, len(w), 100):
            sl = slice(first, first + 100)
            sw = w[sl, d["sid"][:, 0]]
            counts = [
                np.pad(sw[:, idx].cumsum(1, dtype=np.int32), ((0, 0), (1, 0)))
                for idx in order.T
            ]
            budgets = sw.sum(1) * 5 // 100
            for n, k in enumerate(budgets):
                attainable = [c[n, e] for c, e in zip(counts, ends)]
                while True:
                    lower = min(
                        t[t.searchsorted(k, side="right") - 1] for t in attainable
                    )
                    if k == lower:
                        break
                    k = lower
                budgets[n] = k
            lead = []
            for i in range(2):
                hit = counts[i][:, ranks[i]] <= budgets[:, None, None]
                ms = np.where(hit, times[None, :, :, 0], 0).max(-1)
                lead.append((event_w[sl] * ms).sum(1) / den[sl])
            matched.append(lead[0] - lead[1])
        res = {"matched": np.concatenate(matched)}
        if a < 3:
            ms = np.where(ev > fixed(s)[js], times, 0).max(1)
            res["fixed"] = event_w @ (ms[:, 0] - ms[:, 1]) / den
        by_seed.append(res)
    out = {}
    for k in res:
        out[k] = interval(np.mean([v[k] for v in by_seed], 0))
    (Y / f"lead_ci_{arm}.json").write_text(json.dumps(out))
    return arm, out


if __name__ == "__main__":
    mt.D = Y
    mt.path = path
    pairs = gaps()
    decide(pairs, alarms())
    pool(lead_pair, ["E0", "B", "recent", "negative", "shuffle", "mlp"], 6)
