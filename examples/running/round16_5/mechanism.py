"""Split usable time into changes in timing and changes in missed contacts."""

import numpy as np
from .events import assemble, thresholds, write
from .replay import TEST, ARMS
from .analysis import at_threshold, boot, decompose, aggregate, results


def run():
    rows = []
    counts = []
    guard = []
    for label, scenes in [("normal", [4, 5]), ("reverse", [6, 7])]:
        gs = []
        ts = []
        point = []
        for seed in range(3):
            g = assemble(seed, TEST, scenes)[0].select(["moving"])
            t = thresholds(g.safe, 5)
            lead, _ = at_threshold(g.score, g.times, t)
            gs.append(g)
            ts.append(t)
            point.append(decompose(lead[None], np.ones((1, len(lead))))[0])
            x, y = lead[:, 0], lead[:, 2]
            b = (x >= 0) & (y >= 0)
            for ms in [100, 200, 300, 400]:
                counts.append(
                    dict(
                        group=label,
                        seed=seed,
                        ms=ms,
                        E0=100 * (x >= ms).mean(),
                        E2=100 * (y >= ms).mean(),
                        added=((x < ms) & (y >= ms)).sum(),
                        lost=((y < ms) & (x >= ms)).sum(),
                        both_earlier=((y > x) & b).sum(),
                        both_later=((x > y) & b).sum(),
                        both_equal=((x == y) & b).sum(),
                        neither=((x < 0) & (y < 0)).sum(),
                    )
                )
        sim = boot(gs, ts, True, paired_extra=True)
        for j, k in enumerate(
            [
                "both_only_ms",
                "timing_part_ms",
                "detection_part_ms",
                "ge100_pp",
                "ge200_pp",
            ]
        ):
            v = np.array(point)[:, j]
            lo, hi = np.percentile(sim[:, j], [2.5, 97.5])
            rows.append(
                dict(
                    group=label,
                    metric=k,
                    diff=v.mean(),
                    lo=lo,
                    hi=hi,
                    seed0=v[0],
                    seed1=v[1],
                    seed2=v[2],
                )
            )
    for s in range(3):
        g = assemble(s, TEST[:1], [1, 3])[0]
        t = thresholds(g.safe, 5)
        for kind in ("peer", "fixed"):
            per, _, _ = results(g.select([kind]), t)
            for j, a in enumerate(ARMS):
                v = per[j]
                guard.append(
                    dict(
                        seed=s,
                        kind=kind,
                        arm=a,
                        n=v["n"],
                        safe=v["safe"],
                        fp=v["fp"],
                        early=v["early"],
                        lead_ms=v["lead_ms"],
                        ge300=v["ge300"],
                    )
                )
    write("guard", aggregate(guard, ["kind", "arm"], ["n", "safe", "fp"]))
    write(
        "margin",
        aggregate(
            counts,
            ["group", "ms"],
            ["added", "lost", "both_earlier", "both_later", "both_equal", "neither"],
        ),
    )
    write("mechanism", rows)


if __name__ == "__main__":
    run()
