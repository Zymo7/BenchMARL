"""Exploratory false alarm denominators and matched timing decomposition."""

import numpy as np
from .events import assemble, thresholds, write, read, ARMS
from .replay import TEST, path
from .analysis import results, aggregate


def frames(seed):
    negatives = []
    for bank in TEST:
        for scene in [4, 5]:
            with np.load(path((bank, seed, scene))) as d:
                t = np.arange(len(d["near"]))[:, None, None]
                f = d["first"][None, :, None]
                mask = (
                    (t < d["length"])
                    & d["near"]
                    & ((f < 0) | (t + 5 < f))
                    & (t + 5 <= d["duration"][None, :, None])
                )
                negatives.append(d["scores"][mask])
    return np.concatenate(negatives)


def run():
    raw = []
    timing = []
    for s in range(3):
        g = assemble(s, TEST, [4, 5])[0].select(["moving"])
        neg = frames(s)
        for pct in [1, 2, 5]:
            t = thresholds(neg, pct)
            per, _, _ = results(g, t)
            for j, a in enumerate(ARMS):
                x = per[j]
                raw.append(
                    dict(
                        seed=s,
                        arm=a,
                        pct=pct,
                        frames=len(neg),
                        fp_frames=(neg[:, j] > t[j]).sum(),
                        early=x["early"],
                        lead_ms=x["lead_ms"],
                        ge300=x["ge300"],
                        safe_pct=x["fpr"],
                    )
                )
        for sc in [4, 5]:
            sub = assemble(s, TEST, [sc])[0].select(["moving"])
            per, _, _ = results(sub, thresholds(sub.safe, 5))
            for x in per:
                timing.append(
                    dict(
                        seed=s,
                        scene=sc,
                        arm=x["arm"],
                        n=x["n"],
                        safe=x["safe"],
                        fp=x["fp"],
                        early=x["early"],
                        lead_ms=x["lead_ms"],
                        ge300=x["ge300"],
                    )
                )
    write("per_frame", aggregate(raw, ["pct", "arm"], ["frames", "fp_frames"]))
    write("by_layout", aggregate(timing, ["scene", "arm"], ["n", "safe", "fp"]))
    ev = read("events")
    detail = []
    for group in ["normal", "reverse"]:
        for s in range(3):
            select = [
                r
                for r in ev
                if r["group"] == group
                and int(r["seed"]) == s
                and r["method"] == "matched"
            ]
            phase = np.minimum(5, [int(x["phase"]) for x in select]) * 20
            for a in ARMS:
                v = np.array([int(x[a + "_ms"]) for x in select])
                step = np.where(v < 0, 0, (v - phase) // 100 + 1)
                assert ((v < 0) | ((v - phase) % 100 == 0)).all()
                assert (
                    (step >= 3) == [bool(int(x[a + "_early"])) for x in select]
                ).all()
                detail.append(
                    dict(
                        seed=s,
                        group=group,
                        arm=a,
                        **{"step" + str(k): int((step == k).sum()) for k in range(6)},
                    )
                )
    write(
        "timing",
        aggregate(detail, ["group", "arm"], ["step" + str(k) for k in range(6)]),
    )


if __name__ == "__main__":
    run()
