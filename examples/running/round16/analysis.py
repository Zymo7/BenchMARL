"""Matched trajectory metrics and the previously specified decision rule."""

import csv
import json
from functools import lru_cache

import numpy as np
import torch
from .collect import ROOT
from .data import HORIZONS
from .score import GROUPS, MODES, EVAL
from .train import directory, ARMS

TABLE = ROOT / "tables"


def write(name, rows):
    TABLE.mkdir(parents=True, exist_ok=True)
    with (TABLE / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (TABLE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def records():
    return [
        torch.load(EVAL / f"seed{s}.pt", weights_only=True, map_location="cpu")
        for s in range(3)
    ]


@lru_cache(None)
def arrays(arm, group):
    ds = [d[arm]["stats"][group] for d in records()]
    return {k: np.stack([d[k].numpy() for d in ds]) for k in ds[0]}


def ratio(num, den):
    """Undefined rates stay missing, including in a three-seed macro average."""
    return np.divide(
        num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0
    )


def outcomes():
    for group in GROUPS:
        ref = arrays("E0", group)
        for arm in MODES:
            d = arrays(arm, group)
            for key in ("n", "radar_n", "pos"):
                np.testing.assert_array_equal(ref[key], d[key])
            for j, h in enumerate(HORIZONS):
                v = {k: x[..., j].sum(1) for k, x in d.items()}
                assert (v["n"] > 0).all() and (v["radar_n"] > 0).all()
                assert (v["tp"] <= v["pos"]).all()
                assert (v["fp"] <= v["n"] - v["pos"]).all()
                metrics = dict(
                    gap=v["error"] / v["n"],
                    radar=v["radar"] / v["radar_n"],
                    bias=v["signed"] / v["n"],
                    over_02=100 * v["over"] / v["n"],
                    recall=100 * ratio(v["tp"], v["pos"]),
                    fpr=100 * ratio(v["fp"], v["n"] - v["pos"]),
                    precision=100 * ratio(v["tp"], v["tp"] + v["fp"]),
                    logit_threshold=np.array(
                        [float(d0[arm]["threshold"][j]) for d0 in records()]
                    ),
                )
                for i in (0, 1, 2, "all"):
                    counts = {
                        k: int(v[k].sum() if i == "all" else v[k][i])
                        for k in ("n", "radar_n", "pos", "tp", "fp")
                    }
                    vals = {
                        k: float(t.mean() if i == "all" else t[i])
                        for k, t in metrics.items()
                    }
                    yield dict(group=group, arm=arm, h=h, seed=i, **counts, **vals)


@lru_cache(None)
def draws():
    return (
        np.random.default_rng(16077)
        .multinomial(128, np.full(128, 1 / 128), size=10000)
        .astype(float)
    )


@lru_cache(None)
def estimates(arm, group, metric):
    d = arrays(arm, group)
    num, den = {
        "gap": ("error", "n"),
        "radar": ("radar", "radar_n"),
        "recall": ("tp", "pos"),
        "fpr": ("fp", "neg"),
    }[metric]
    n = d[num][..., 1]
    m = (d[den] if den != "neg" else d["n"] - d["pos"])[..., 1]
    val = ratio(n.sum(1), m.sum(1))
    reps = ratio(draws() @ n.T, draws() @ m.T).mean(1)
    return val, reps


def pairs():
    comparisons = [("E0", a) for a in MODES[1:]] + [
        (a, "E2") for a in ("E1", "E3", "E4", "E2shuffle")
    ]
    for group in GROUPS:
        for metric in ("gap", "radar", "recall", "fpr"):
            for ref, arm in comparisons:
                a, x = estimates(ref, group, metric)
                b, y = estimates(arm, group, metric)
                if metric in ("gap", "radar"):
                    eff = 100 * (1 - b.mean() / a.mean())
                    sim = 100 * (1 - y / x)
                    seed = 100 * (1 - b / a)
                else:
                    eff = 100 * (b - a).mean()
                    sim = 100 * (y - x)
                    seed = 100 * (b - a)
                # Never silently discard replicates that are missing a seed.
                lo, hi = np.percentile(sim, [2.5, 97.5])
                yield dict(
                    group=group,
                    metric=metric,
                    reference=ref,
                    arm=arm,
                    estimate=eff,
                    lo=lo,
                    hi=hi,
                    valid_draws=int(np.isfinite(sim).sum()),
                    seed0=seed[0],
                    seed1=seed[1],
                    seed2=seed[2],
                )


def adaptation():
    seq = []
    summaries = []
    for arm in MODES:
        values = np.stack([d[arm]["event"].numpy() for d in records()])
        n = values[..., 0]
        normal = (values[..., 1] / n).mean(0)
        reverse = (values[..., 2] / n).mean(0)
        assert np.max(np.abs(normal[:3] - reverse[:3])) < 1e-6
        for i, t in enumerate(range(-5, 21)):
            seq.append(
                dict(
                    arm=arm,
                    t=t,
                    n=int(n[:, i].sum()),
                    normal=normal[i],
                    reverse=reverse[i],
                    excess=reverse[i] - normal[i],
                )
            )
        good = reverse[5:] <= 1.10 * normal[5:]
        elevated = reverse[5:8].mean() > 1.1 * normal[5:8].mean()
        at = next((i for i in range(len(good) - 2) if good[i : i + 3].all()), None)
        summaries.append(
            dict(
                arm=arm,
                first3normal=normal[5:8].mean(),
                first3reverse=reverse[5:8].mean(),
                recovery_start_step=(
                    "no_initial_rise"
                    if not elevated
                    else ("censored" if at is None else at)
                ),
                mean_excess=(reverse[5:] - normal[5:]).mean(),
            )
        )
    write("event_curve", seq)
    write("recovery", summaries)


def build():
    meta = []
    for g in ARMS:
        for seed in range(3):
            r = json.loads((directory(g, seed) / "done.json").read_text())
            r["total"] = r["params"] + (0 if g == "E0" else meta[seed]["params"])
            meta.append(r)
    write("checkpoints", meta)
    outcomes_list = list(outcomes())
    write("outcomes", outcomes_list)
    rows = list(pairs())
    write("paired", rows)
    adaptation()

    def find(group, ref):
        return next(
            r
            for r in rows
            if r["group"] == group
            and r["reference"] == ref
            and r["metric"] == "gap"
            and r["arm"] == "E2"
        )

    primary = find("moving", "E0")
    control = find("moving", "E4")
    fixed = find("fixed", "E0")
    verdict = dict(
        reduction_15=bool(primary["estimate"] >= 15),
        three_seeds=bool(min(primary["seed" + str(i)] for i in range(3)) > 0),
        lower_bound_positive=bool(primary["lo"] > 0),
        better_than_matched=bool(control["estimate"] > 0),
        static_ok=bool(fixed["estimate"] >= -5),
    )
    (ROOT / "decision.json").write_text(
        json.dumps(dict(criteria=verdict, passed=all(verdict.values())), indent=2)
    )
    print(verdict)
    for r in outcomes_list:
        if r["group"] == "moving" and r["seed"] == "all" and r["h"] == 3:
            print(r)
    for r in (primary, control, fixed):
        print(r)


if __name__ == "__main__":
    build()
