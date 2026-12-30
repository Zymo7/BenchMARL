"""Historical endpoint-only archive. Use round14.review for the corrected tables."""

import csv
import hashlib
import json
from functools import lru_cache
import numpy as np
import torch

from .world import ROOT, BRANCHES, REWARDS, POINTS
from .evaluate import STAT, WINDOWS, REF, EXTRA, SETS, archive_target, weights, jobs
from .health import read

GROUPS = (*REF, *REWARDS, "prefix", *BRANCHES)
LAYOUT = {"static": slice(0, 256), "moving": slice(256, 512), "both": slice(0, 512)}
EVENTS = ("safe", "hit", "timeout")
TYPES = ("peer", "fixed", "dynamic")
TABLE = ROOT / "tables"


def save(name, rows):
    TABLE.mkdir(exist_ok=True)
    with (TABLE / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def selected():
    return json.loads((ROOT / "selection.json").read_text())["selected"]


@lru_cache(None)
def get(group, seed, split, mode="on"):
    job = group, seed, split, mode
    data = torch.load(archive_target(*job), weights_only=True, map_location="cpu")
    assert tuple(data[k] for k in ("group", "seed", "split", "mode")) == job
    meta = json.loads((ROOT / "maps/manifest.json").read_text())[split]
    assert data["map_hash"] == meta["hash"]
    assert (
        data["weights"] == hashlib.sha256(weights(group, seed).read_bytes()).hexdigest()
    )
    assert data["outcome"].shape == (meta["count"],)
    for key, v in data.items():
        if isinstance(v, torch.Tensor):
            assert v.isfinite().all(), (job, key)
            data[key] = v.numpy()
    assert np.array_equal(data["first"].any(1), data["outcome"] == 1)
    assert np.array_equal(data["hits"].any(1), data["outcome"] == 1)
    return data


def series(group, split, layout, k="outcome", mode="on"):
    return np.stack([get(group, s, split, mode)[k][LAYOUT[layout]] for s in range(3)])


def summarize(group, split, layout, mode="on", seed=None):
    def arr(k):
        x = series(group, split, layout, k, mode)
        return x if seed is None else x[seed : seed + 1]

    x = arr("outcome")
    first = arr("first")
    hits = arr("hits")
    a = dict(
        split=split,
        layout=layout,
        group=group,
        mode=mode,
        seed="all" if seed is None else seed,
        n=x.size,
    )
    for i, key in enumerate(EVENTS):
        p = (x == i).mean(1) * 100
        a[key] = p.mean()
        a[key + "_n"] = int((x == i).sum())
        a[key + "_sd"] = p.std(ddof=1) if seed is None else ""
    for i, name in enumerate(TYPES):
        a["first_" + name] = int(first[..., i].sum())
        a["any_" + name] = 100 * hits[..., i].mean()
    a["multiple"] = int((first.sum(-1) > 1).sum())
    a["completed"] = arr("complete").mean() * 100
    for k in ("time", "path", "gap"):
        a["safe_" + k] = float(arr(k)[x == 0].mean()) if (x == 0).any() else ""
    a["safe_tight"] = int(((x == 0) & (arr("gap") <= 0.03)).sum())
    a["early_hit"] = int(((x == 1) & (arr("first_time") <= 24)).sum())
    return a


def compare(ref, candidate, split, layout, ref_mode="on", mode="on"):
    x = series(ref, split, layout, mode=ref_mode)
    y = series(candidate, split, layout, mode=mode)
    result = dict(
        split=split,
        layout=layout,
        reference=ref,
        ref_mode=ref_mode,
        candidate=candidate,
        mode=mode,
        n=x.size,
    )
    for i, k in enumerate(EVENTS):
        d = ((y == i).astype(float) - (x == i)) * 100
        seeds = d.mean(1)
        result[k + "_pp"] = seeds.mean()
        result[k + "_sd"] = seeds.std(ddof=1)
        for j, s in enumerate(seeds):
            result[k + str(j)] = s
        for j, n in enumerate(EVENTS):
            result[k + "_to_" + n] = int(((x == i) & (y == j)).sum())
    for label in ("first", "hits"):
        a = series(ref, split, layout, label, ref_mode)
        b = series(candidate, split, layout, label, mode)
        for i, name in enumerate(TYPES):
            result[label + "_" + name + "_pp"] = 100 * (
                b[..., i].mean() - a[..., i].mean()
            )
    return result


def paired_intervals(split, layout, reference, ref_mode):
    # Resample MAPS, keeping the three seed outcomes of one map together.
    # These intervals do not express generalization to additional training seeds.
    rng = np.random.default_rng(14000)
    vals = []
    for key, idx in [("safe", 0), ("hit", 1)]:
        x = series(reference, split, layout, mode=ref_mode)
        y = series("HC1", split, layout)
        d = ((y == idx).astype(float) - (x == idx)) * 100
        boot = 0
        for s in d.mean(0).reshape(-1, 256):
            boot = boot + rng.choice(s, size=(10000, 256)).mean(1)
        boot /= d.shape[1] / 256
        lo, hi = np.percentile(boot, [2.5, 97.5])
        vals.append(
            dict(
                split=split,
                layout=layout,
                reference=reference,
                ref_mode=ref_mode,
                metric=key,
                delta=d.mean(),
                map_lo=lo,
                map_hi=hi,
                seed_min=d.mean(1).min(),
                seed_max=d.mean(1).max(),
            )
        )
    return vals


def diagnostics(groups):
    rows = []
    for group in groups:
        if group in REF:
            continue
        for layout, sl in LAYOUT.items():
            for window in WINDOWS:
                vals = np.stack(
                    [
                        get(group, s, "test")["diagnostics"][window][sl]
                        .double()
                        .sum(0)
                        .numpy()
                        for s in range(3)
                    ]
                )
                for seed, row in enumerate([*vals, vals.sum(0)]):
                    out = dict(
                        group=group,
                        layout=layout,
                        window=window,
                        seed=seed if seed != 3 else "all",
                        agent_steps=int(row[0]),
                    )
                    out.update(dict(zip(STAT, row[1:] / max(row[0], 1))))
                    rows.append(out)
    return rows


def status(groups, star):
    rows = []
    lines = []
    for g in groups:
        if g in REF or g == "prefix":
            continue
        for seed in range(3):
            path = ROOT / "runs" / f"{g}-{seed}"
            conf = json.loads((path / "settings.json").read_text())
            assert (
                conf["frames"] == 3002368
                and conf["seed"] == seed
                and conf["group"] == g
            )
            assert conf["reward"] == (g if g in REWARDS else star)
            train = read(path / "train.csv")
            assert [int(r["batch"]) for r in train] == list(
                range(conf["start"] + 1, 734)
            )
            assert all(np.isfinite([float(v) for v in r.values()]).all() for r in train)
            assert all(
                sum(int(r[f"layout{i}"]) for i in range(4)) == 4096 for r in train
            )
            val = read(path / "val.csv")
            assert [int(r["batch"]) for r in val] == sorted(
                b for b in POINTS if b > conf["start"]
            )
            if g in BRANCHES:
                start = read(ROOT / "runs" / f"{star}-{seed}" / "val.csv")
                val = [r for r in start if int(r["batch"]) == 512] + val
            for item in val:
                lines.append(
                    dict(group=g, seed=seed, **{k: int(v) for k, v in item.items()})
                )
            m = dict(
                group=g,
                seed=seed,
                reward=conf["reward"],
                params=conf["params"],
                trainable=conf["trainable"],
                batches=len(train),
                new_frames=len(train) * 4096,
                path_frames=conf["frames"],
                seconds=conf["seconds"],
                updates=len(train) * 32,
                params_hash=hashlib.sha256(
                    (path / "actor.pt").read_bytes()
                ).hexdigest(),
            )
            for metric in ("safe", "hit", "timeout"):
                scores = np.array(
                    [
                        (int(r["static_" + metric]) + int(r["moving_" + metric])) / 1.28
                        for r in val
                    ]
                )
                m[metric + "_end"] = scores[-1]
                m[metric + "_late"] = scores[-3:].mean()
                m[metric + "_prev"] = scores[-6:-3].mean()
                m[metric + "_change"] = scores[-3:].mean() - scores[-6:-3].mean()
            for i in range(4):
                m["exposure" + str(i)] = sum(int(r["layout" + str(i)]) for r in train)
            for k in (
                "risk",
                "risk_active",
                "near",
                "reward",
                "correction",
                "eta",
                "kl",
                "clip",
                "grad_actor",
            ):
                m[k + "_late"] = np.mean([float(r[k]) for r in train[-64:]])
            m["peak_actor"] = max(float(r["peak_actor"]) for r in train)
            m["peak_critic"] = max(float(r["peak_critic"]) for r in train)
            m["episodes"] = sum(int(r["episodes"]) for r in train)
            m["maps"] = int(train[-1]["maps"])
            rows.append(m)
    return rows, lines


def build():
    star = selected()
    for job in jobs():
        get(*job)
    for g in BRANCHES:
        for s in range(3):
            if g != "Joint":
                for sp in SETS if g == "HC1" else ["test"]:
                    off = get(g, s, sp, "off")
                    base = get("prefix", s, sp)
                    for k in (
                        "outcome",
                        "first",
                        "hits",
                        "gap",
                        "time",
                        "path",
                        "first_time",
                    ):
                        assert np.array_equal(off[k], base[k]), (g, s, sp, k)
    for mode in EXTRA[3:]:
        assert np.array_equal(
            series("HC1", "test", "both", "onset"),
            series("HC1", "test", "both", "onset", mode),
        )
    allkeys = list(dict.fromkeys((g, sp, m) for g, s, sp, m in jobs()))
    args = [(g, sp, layout, m) for g, sp, m in allkeys for layout in LAYOUT]
    save("outcomes", [summarize(*a) for a in args])
    save("seeds", [summarize(*a, s) for a in args for s in range(3)])
    save("diagnostics", diagnostics(GROUPS))
    save(
        "interventions",
        [compare(g, g, sp, layout, m, "on") for g, sp, layout, m in args if m != "on"],
    )
    pairs = [
        ("P3old", "R00"),
        ("R00", "R10"),
        ("R00", "R01"),
        ("R00", "R11"),
        ("R01", "R11"),
        ("R10", "R11"),
        *[(star, g) for g in (*BRANCHES, "F", "D", "P3old", "prefix")],
        *[(g, "HC1") for g in ("FF1", "GRU1", "prefix", "HA1", "HB1", "HC0")],
        ("HA0", "HA1"),
        ("HA0", "HB0"),
        ("HA1", "HB1"),
        ("HB0", "HC0"),
        ("HB0", "HB1"),
        ("HC1", "Lag3"),
        ("HA0", "Joint"),
        ("FF0", "FF1"),
        ("GRU0", "GRU1"),
    ]
    save(
        "comparisons",
        [
            compare(r, c, sp, layout)
            for sp in SETS
            for r, c in pairs
            for layout in LAYOUT
        ],
    )
    save(
        "map_intervals",
        [
            row
            for sp in SETS
            for layout in LAYOUT
            for ref, mode in (
                (star, "on"),
                ("HC1", "off"),
                ("FF1", "on"),
                ("GRU1", "on"),
            )
            for row in paired_intervals(sp, layout, ref, mode)
        ],
    )
    rows, lines = status(GROUPS, star)
    assert sum(r["new_frames"] for r in rows) == 68616192 and len(rows) == 48
    save("status", rows)
    save("validation", lines)
    checks = []
    for group in (*REWARDS, "HC1"):
        for s in range(3):
            x = get(group, s, "val")
            r = next(
                r
                for r in lines
                if r["group"] == group and r["seed"] == s and r["batch"] == 733
            )
            for layout, t in zip(("static", "moving"), np.split(x["outcome"], 2)):
                checks.append(
                    dict(
                        group=group,
                        seed=s,
                        layout=layout,
                        **{"gpu_" + k: r[layout + "_" + k] for k in EVENTS},
                        **{
                            "native_" + k: int((t == i).sum())
                            for i, k in enumerate(EVENTS)
                        },
                    )
                )
    save("backend", checks)
    print(
        "Audited",
        len(rows),
        "paths;",
        len(list(jobs())),
        "batches;",
        sum(r["updates"] for r in rows),
        "updates. Selected",
        star,
    )


if __name__ == "__main__":
    build()
