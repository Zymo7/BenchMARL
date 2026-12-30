"""One isolated holdout for the fixed gap readout experiment."""

import sys
import json
import numpy as np
import torch
from .gap_explore import setup, X, CHECK, rp, c, inputs, head, features, load, pool
from .repair import D, NEW, BANKS
from .interventions import events
from . import repair_metrics as mt, repair_ci as ci


def collect():
    assert json.loads((X / "val.json").read_text())["proceed"]
    seen = set()
    maps = {}
    for b in BANKS + NEW + CHECK:
        for sc in (4, 5):
            a = c.layout(b, sc)
            ids = {v.tobytes() for v in a.numpy()}
            if b in CHECK:
                assert len(ids) == 256 and not ids.intersection(seen)
                assert torch.equal(a, c.layout(b, sc + 2))
                maps[f"{b}-{sc}"] = c.digest(a)
            seen.update(ids)
    (X / "maps.json").write_text(json.dumps(maps, indent=2))
    pool(c.run, [(b, s, sc) for b in CHECK for s in range(3) for sc in (6, 7)], 12)


if __name__ == "__main__" and sys.argv[1] == "collect":
    setup()
    collect()

ARMS = ["E0", "B", "static", "E1", "dynamic", "off"]


def path(j):
    return X / ("%d-%d-%d.npz" % j)


@torch.no_grad()
def score(j):
    bank, s, sc = j
    d, z = rp.data(j)
    m = load("E2", s)
    x, h, g, b, risk = inputs(z, m)
    if j == (CHECK[0], 0, 6):
        sub = {k: v[:45, :16] for k, v in z.items()}
        for tiny, full in zip(inputs(sub, m), (x, h, g, b, risk)):
            torch.testing.assert_close(tiny, full[:45, :16], atol=1e-5, rtol=1e-5)
    pred = {"E0": g, "B": b}
    for name in ("static", "dynamic"):
        model = head(x.size(-1) + 2)
        model.load_state_dict(torch.load(X / f"{name}-{s}.pt", weights_only=True))
        correction = model(features(x, h, name)).squeeze(-1) * 0.02
        pred[name] = (b if name == "dynamic" else g) + correction
        if name == "dynamic":
            pred["off"] = g + model(features(x, h, "static")).squeeze(-1) * 0.02
    pred["E1"] = rp.forward("E1", s, z, False)[0][..., 1]
    ev = events(d, z, risk.numpy(), sc)
    for k in ["safe", "ev"]:
        ev[k] = ev[k][..., [0, 1, 1, 1, 1, 1]]
    mask = z["mask"][..., 1] & z["small"]

    def reduce(t):
        return torch.stack(
            [
                t[start:r].double().reshape(r - start, 256, 4).sum((0, 2))
                for start, r in [
                    (32, 47),
                    (32, 33),
                    (33, 37),
                    (37, 47),
                    (22, 32),
                    (47, 62),
                ]
            ]
        ).numpy()

    mae = np.stack(
        [reduce((pred[a].clamp(0, 0.5) - z["gap"][..., 1]).abs() * mask) for a in ARMS]
    )
    assert np.isfinite(mae).all()
    np.savez_compressed(
        path(j), names=ARMS, gapnames=ARMS, n=reduce(mask), mae=mae, **ev
    )
    return j, len(ev["ids"])


def report():
    mt.path = path
    mt.D = X
    ci.NEW = CHECK
    ci.D = X
    cuts = json.loads((D / "new_cuts.json").read_text())
    gaprows = []
    rows = []
    for s in range(3):
        cfg = cuts[str(s)]
        cut = np.array(
            [cfg["cuts"][cfg["names"].index(a)] for a in ["E0"] + ["R1.5"] * 5]
        )
        cuts[str(s)] = dict(names=ARMS, cuts=cut.tolist())
        for sc in [6, 7]:
            d = mt.arrays(CHECK, s, sc)
            maes = d["mae"].sum(-1) / d["n"].sum(-1)
            for mode, t in [("fixed", cut), ("matched", mt.thresholds(d["safe"], 5))]:
                hit = d["ev"] > t
                lead = np.where(hit, d["times"][..., None], 0).max(1)
                for i in [0, 4]:
                    rows.append(
                        dict(
                            seed=s,
                            scene=sc,
                            mode=mode,
                            arm=ARMS[i],
                            contacts=len(lead),
                            miss=int((~hit[..., i].any(1)).sum()),
                            lead=lead[:, i].mean(),
                            delta=(lead[:, i] - lead[:, 0]).mean(),
                            fpr=100 * (d["safe"][:, i] > t[i]).mean(),
                        )
                    )
            for a, values in zip(ARMS, maes):
                assert np.isfinite(values).all()
                gaprows.append(
                    dict(
                        seed=s,
                        scene=sc,
                        arm=a,
                        **dict(
                            zip(
                                [
                                    "main",
                                    "tick32",
                                    "tick33_36",
                                    "tick37_46",
                                    "pre",
                                    "late",
                                ],
                                values,
                            )
                        ),
                    )
                )
    mt.save("lead.csv", rows)
    mt.save("mae.csv", gaprows)
    (X / "check_cuts.json").write_text(json.dumps(cuts, indent=2))
    for sc in [6, 7]:
        for a in ARMS:
            g = np.array(
                [r["main"] for r in gaprows if r["scene"] == sc and r["arm"] == a]
            )
            if a == "E0":
                ref = g
            print(sc, a, g, 100 * (1 - g.mean() / ref.mean()))
        for mode in ["fixed", "matched"]:
            for a in ["E0", "dynamic"]:
                rr = [
                    r
                    for r in rows
                    if r["scene"] == sc and r["mode"] == mode and r["arm"] == a
                ]
                print(
                    sc,
                    mode,
                    a,
                    np.mean([r["delta"] for r in rr]),
                    sum(r["miss"] for r in rr),
                    np.mean([r["fpr"] for r in rr]),
                )
    draws = (
        np.random.default_rng(18401)
        .multinomial(256, [1 / 256] * 256, size=(10000, 2))
        .reshape(10000, -1)
        .astype(float)
    )
    vals = []
    for s in range(3):
        d = mt.arrays(CHECK, s, 6)
        vals.append((draws @ d["mae"][:, 0].T) / (draws @ d["n"][0])[:, None])
    avg = np.mean(vals, 0)
    contrasts = []
    for i, j in [(4, 0), (2, 0), (4, 2), (4, 5), (4, 1), (3, 0)]:
        v = 100 * (1 - avg[:, i] / avg[:, j])
        lo, hi = np.percentile(v, [2.5, 97.5])
        contrasts.append(dict(arm=ARMS[i], ref=ARMS[j], lo=lo, hi=hi))
    mt.save("contrasts.csv", contrasts)
    ci.evaluate(("check", "dynamic"))


if __name__ == "__main__" and sys.argv[1] == "score":
    setup()
    seq = [(b, s, a) for b in CHECK for s in range(3) for a in (6, 7)]
    print(score(seq[0]), flush=True)
    pool(score, seq[1:], 8)
    report()
