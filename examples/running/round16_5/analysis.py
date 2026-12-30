"""Event-level early warning comparisons. No training or threshold tuning."""

import numpy as np
from .replay import TEST
from .events import ARMS, BUDGETS, assemble, read, write, thresholds

PAIRS = [
    ("E0", "E1"),
    ("E0", "E2"),
    ("E0", "E4"),
    ("E0", "recent"),
    ("recent", "E2"),
    ("E4", "E2"),
    ("E1", "E2"),
]
BOOT = 5000
METRICS = ["early", "lead_ms", "ge300", "detected"]


def at_threshold(score, times, t):
    hit = score > t
    lead = np.where(hit, times[:, :, None], -1).max(axis=1)
    return lead, hit[:, :3].any(axis=1)


def results(g, t):
    lead, early = at_threshold(g.score, g.times, t)
    delay = lead.clip(0)
    fp = (g.safe > t).sum(0)
    rows = []
    for j, a in enumerate(ARMS):
        alarm = g.ticks[:, j] > t[j]
        x = lead[:, j]
        rows.append(
            dict(
                arm=a,
                threshold=t[j],
                n=len(x),
                safe=len(g.safe),
                fp=fp[j],
                fpr=100 * fp[j] / len(g.safe),
                fp_ms=100 * alarm.sum() / len(g.safe),
                fp_tick_pct=100 * alarm.mean(),
                fp_duration_ms=100 * alarm.sum() / max(1, fp[j]),
                early_n=early[:, j].sum(),
                early=100 * early[:, j].mean() if len(x) else np.nan,
                lead_ms=delay[:, j].mean() if len(x) else np.nan,
                ge300=100 * (x >= 300).mean() if len(x) else np.nan,
                detected=100 * (x >= 0).mean() if len(x) else np.nan,
                miss=(x < 0).sum(),
                median_ms=np.median(delay[:, j]) if len(x) else np.nan,
                first5=100 * (g.score[:, 0, j] > t[j]).mean() if len(x) else np.nan,
            )
        )
    return rows, lead, early


def paired(lead, early, ref, arm):
    i, j = ARMS.index(ref), ARMS.index(arm)
    x, y = lead[:, i], lead[:, j]
    both = (x >= 0) & (y >= 0)
    delta = y.clip(0) - x.clip(0)
    return dict(
        earlier=(delta > 0).sum(),
        later=(delta < 0).sum(),
        same=(delta == 0).sum(),
        both=both.sum(),
        both_diff_ms=delta[both].mean() if both.any() else float("nan"),
        added=((x < 0) & (y >= 0)).sum(),
        lost=((x >= 0) & (y < 0)).sum(),
        new_early=(early[:, j] & ~early[:, i]).sum(),
        lost_early=(early[:, i] & ~early[:, j]).sum(),
        earlier_ms=delta.clip(0).sum(),
        later_ms=(-delta).clip(0).sum(),
    )


def boot(groups, ts, matched, paired_extra=False):
    # One multinomial draw per map ID, shared across seeds and both tasks.
    maps = len(TEST) * 256
    rng = np.random.default_rng(165381)
    draws = rng.multinomial(maps, np.full(maps, 1 / maps), size=BOOT).astype(np.int16)
    estimates = np.zeros((BOOT, len(ARMS), 4))
    extra = np.zeros((BOOT, 5))
    for g, t in zip(groups, ts):
        order = np.argsort(-g.safe, axis=0)
        for begin in range(0, BOOT, 125):
            W = draws[begin : begin + 125]
            pos = W[:, g.event_id]
            norm = pos.sum(1)[:, None]
            assert (norm > 0).all()
            if matched:
                # Repeated copies of a sampled map stay together. Use the
                # negative empirical 95th percentile in each bootstrap sample.
                count = (W @ np.bincount(g.safe_id, minlength=maps)) // 20
                v = []
                for j in range(len(ARMS)):
                    top = order[: len(g.safe) // 5, j]
                    cum = W[:, g.safe_id[top]].cumsum(1, dtype=np.int32)
                    rank = (cum <= count[:, None]).sum(1)
                    assert (rank < len(top)).all()
                    v.append(g.safe[top[rank], j])
                cut = np.stack(v, 1)[:, None, :]
            else:
                cut = t
            lead = np.full((len(W), len(g.score), len(ARMS)), -1, dtype=np.int16)
            for k in range(5):
                hit = g.score[None, :, k, :] > cut
                np.copyto(
                    lead,
                    g.times[None, :, k, None],
                    where=(lead < 0) & hit,
                    casting="unsafe",
                )
                if k == 2:
                    early = lead >= 0
            if paired_extra:
                extra[begin : begin + len(W)] += decompose(lead, pos) / 3
                continue
            for j, y in enumerate((early, lead.clip(0), lead >= 300, lead >= 0)):
                estimates[begin : begin + len(W), :, j] += (
                    np.einsum("be,bea->ba", pos, y, dtype=np.float64)
                    / norm
                    * (1 if j == 1 else 100)
                    / 3
                )
    return extra if paired_extra else estimates


def decompose(lead, weights):
    x, y = lead[:, :, 0], lead[:, :, 2]
    seen = (x >= 0) & (y >= 0)
    delta = y.clip(0) - x.clip(0)
    n = weights.sum(1)
    both = (delta * seen * weights.astype(float)).sum(1)
    return np.stack(
        [
            both / (seen * weights).sum(1),
            both / n,
            (delta * (~seen) * weights.astype(float)).sum(1) / n,
            100 * ((y >= 100) * weights - (x >= 100) * weights).sum(1) / n,
            100 * ((y >= 200) * weights - (x >= 200) * weights).sum(1) / n,
        ],
        1,
    )


def aggregate(rows, keys, sums):
    out = []
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    for _, rr in grouped.items():
        assert [r["seed"] for r in rr] == [0, 1, 2]
        out.extend(rr)
        avg = {}
        for k in rr[0]:
            vals = [r[k] for r in rr]
            if k in keys:
                avg[k] = vals[0]
            elif k == "seed":
                avg[k] = "all"
            elif k == "threshold":
                avg[k] = ""
            else:
                avg[k] = sum(vals) if k in sums else np.mean(vals)
        out.append(avg)
    return out


def build():
    cal = {
        (int(r["seed"]), int(r["pct"]), r["arm"]): float(r["threshold"])
        for r in read("calibration")
    }
    rows = []
    comparisons = []
    counts = []
    detail = []
    intervals = []
    for group, scenes, banks in [
        ("normal", [4, 5], TEST),
        ("reverse", [6, 7], TEST),
        ("open", [0, 2], TEST[:1]),
        ("fixed", [1, 3], TEST[:1]),
    ]:
        gs = []
        for s in range(3):
            g, c = assemble(s, banks, scenes)
            gs.append(g)
            counts.extend(c)
        print(group, [(len(g.safe), len(g.score)) for g in gs], flush=True)
        moving = group in ("normal", "reverse")
        for method in ["matched", "frozen"] if moving else ["frozen"]:
            for pct in BUDGETS if moving else (5,):
                ts = [
                    thresholds(g.safe, pct)
                    if method == "matched"
                    else np.array([cal[s, pct, a] for a in ARMS])
                    for s, g in enumerate(gs)
                ]
                subsets = (
                    [("moving", ["moving"], None)]
                    if moving
                    else [("any", ["peer", "fixed"], None)]
                )
                if pct == 5 and moving:
                    subsets.extend(
                        [
                            ("cross", ["moving"], scenes[:1]),
                            ("swarm", ["moving"], scenes[1:]),
                            ("peer", ["peer"], None),
                            ("fixed", ["fixed"], None),
                        ]
                    )
                for subset, kind, which in subsets:
                    sub = [g.select(kind, which) for g in gs]
                    spec = dict(group=group, method=method, pct=pct, subset=subset)
                    values = []
                    for seed, (g, t) in enumerate(zip(sub, ts)):
                        per, lead, early = results(g, t)
                        values.append(per)
                        rows.extend(dict(**spec, seed=seed, **r) for r in per)
                        if pct == 5:
                            for ref, a in PAIRS:
                                comparisons.append(
                                    dict(
                                        **spec,
                                        seed=seed,
                                        ref=ref,
                                        arm=a,
                                        **paired(lead, early, ref, a),
                                    )
                                )
                            if subset == "moving":
                                for i, (bank, num, first, phase, agents) in enumerate(
                                    g.meta
                                ):
                                    row = dict(
                                        group=group,
                                        method=method,
                                        seed=seed,
                                        bank=bank,
                                        map=num,
                                        scene=g.scene[i],
                                        step=first,
                                        phase=phase,
                                        agents_bitmask=agents,
                                    )
                                    for j, a in enumerate(ARMS):
                                        row[a + "_ms"] = lead[i, j]
                                        row[a + "_early"] = int(early[i, j])
                                    detail.append(row)
                    if pct == 5 and subset == "moving":
                        b = boot(sub, ts, method == "matched")
                        for ref, a in PAIRS:
                            i, j = ARMS.index(ref), ARMS.index(a)
                            for h, m in enumerate(METRICS):
                                d = [v[j][m] - v[i][m] for v in values]
                                lo, hi = np.percentile(
                                    b[:, j, h] - b[:, i, h], [2.5, 97.5]
                                )
                                intervals.append(
                                    dict(
                                        **spec,
                                        ref=ref,
                                        arm=a,
                                        metric=m,
                                        diff=np.mean(d),
                                        lo=lo,
                                        hi=hi,
                                        seed0=d[0],
                                        seed1=d[1],
                                        seed2=d[2],
                                    )
                                )
    write(
        "outcomes",
        aggregate(
            rows,
            ["group", "method", "pct", "subset", "arm"],
            ["n", "safe", "fp", "early_n", "miss"],
        ),
    )
    write(
        "paired",
        aggregate(
            comparisons,
            ["group", "method", "pct", "subset", "ref", "arm"],
            [
                "earlier",
                "later",
                "same",
                "both",
                "added",
                "lost",
                "new_early",
                "lost_early",
                "earlier_ms",
                "later_ms",
            ],
        ),
    )
    write("intervals", intervals)
    write("events", detail)
    write("counts", counts)


if __name__ == "__main__":
    build()
