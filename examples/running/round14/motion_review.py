"""Paired round 14 motion comparison under one fixed collision definition."""

import csv
from functools import lru_cache

import numpy as np
import torch

from .evaluate import CONTINUOUS, SETS, STAT, WINDOWS, EXTRA, review_jobs, target
from .review import ARM, GROUPS, SCENES, EVENTS, branch_ref, draws, get, scores, subset
from .world import BRANCHES

TABLE = CONTINUOUS / "tables"
MOTIONS = ("whole", "continuous")
POOLED = "test+confirm"


def write(name, rows):
    TABLE.mkdir(parents=True, exist_ok=True)
    with (TABLE / (name + ".csv")).open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


@lru_cache(None)
def load(job):
    old = get(*job)
    raw = torch.load(
        target(*job, continuous=True), weights_only=True, map_location="cpu"
    )
    assert raw["motion"] == "continuous"
    for k in ("weights", "map_hash", "group", "seed", "split", "mode", "reward"):
        assert raw[k] == old[k], (job, k)
    n = len(old["outcome"]) // 2
    for k, v in raw.items():
        if torch.is_tensor(v):
            assert v.isfinite().all()
            raw[k] = v.numpy()
            assert np.array_equal(raw[k][:n], old[k][:n]), (job, k)
    y = raw["outcome"]
    assert np.array_equal(raw["hits"], raw["gap_type"] <= 0.005)
    assert np.array_equal(raw["gap"], raw["gap_type"].min(1))
    assert np.array_equal(
        y, np.where(raw["gap"] <= 0.005, 1, np.where(raw["complete"], 0, 2))
    )
    assert np.array_equal(y == 1, raw["first"].any(1))
    assert np.array_equal(y == 1, raw["first_time"] > 0)
    assert not ((raw["peak_force"] > 0) & (y != 1)).any()
    assert (raw["first_time"] <= raw["time"]).all()
    assert not (raw["first_phase"] == 0).any(), job
    return old, raw


@lru_cache(None)
def data(g, sp, m, motion, scene):
    if sp == POOLED:
        parts = [data(g, s, m, motion, scene) for s in SETS[:2]]
        return {k: np.concatenate([d[k] for d in parts], 1) for k in parts[0]}
    raw = [load((g, i, sp, m))[MOTIONS.index(motion)] for i in range(3)]
    return subset(
        {
            k: np.stack([r[k] for r in raw])
            for k in raw[0]
            if isinstance(raw[0][k], np.ndarray)
        },
        scene,
    )


def metrics(d):
    flags = {k: v for k, v in scores(d).items() if not k.startswith("old_")}
    flags.update(
        dynamic_overlap=d["gap_type"][..., 2] < 0,
        first_dynamic=d["first"][..., 2],
        first_fixed=d["first"][..., 1],
        first_peer=d["first"][..., 0],
        initial=d["first_phase"] == 0,
    )
    return flags


def ci(delta, sp, scene):
    start = SETS.index(sp.split("+")[0]) * 2 + int(scene == "moving")
    stride = 2 if sp == POOLED else 1
    per_map = delta.mean(0).reshape(-1, 256).astype(np.float32)
    reps = sum(draws(start + stride * i) @ x for i, x in enumerate(per_map)) / len(
        per_map
    )
    return np.percentile(reps, [2.5, 97.5])


def compare(a, b, sp, scene, kind, g, m, motion):
    row = dict(
        comparison=kind,
        group=g,
        mode=m,
        motion=motion,
        split=sp,
        layout=scene,
        n=a["outcome"].size,
    )
    x, y = metrics(a), metrics(b)
    for k, v in x.items():
        w = y[k]
        diff = 100 * (w.astype(float) - v)
        row.update(
            {
                k + "_before": v.sum(),
                k + "_after": w.sum(),
                k + "_pct_before": 100 * v.mean(),
                k + "_pct_after": 100 * w.mean(),
                k + "_pp": diff.mean(),
                k + "_removed": (v & ~w).sum(),
                k + "_added": (~v & w).sum(),
            }
        )
        if k in ("safe", "hit", "dynamic", "dynamic_overlap", "overlap"):
            row[k + "_lo"], row[k + "_hi"] = ci(diff, sp, scene)
            for i, value in enumerate(diff.mean(1)):
                row[k + "_seed" + str(i)] = value
    for i, u in enumerate(EVENTS):
        for j, v in enumerate(EVENTS):
            row[u + "_to_" + v] = ((a["outcome"] == i) & (b["outcome"] == j)).sum()
    start = a["first_phase"] == 0
    row["initial_still_hit"] = (start & y["hit"]).sum()
    row["initial_now_safe"] = (start & y["safe"]).sum()
    for name, d in (("before", a), ("after", b)):
        row["mean_peak_force_" + name] = d["peak_force"].mean()
        row["mean_penetration_" + name] = np.maximum(-d["gap"], 0).mean()
        row["mean_dynamic_penetration_" + name] = np.maximum(
            -d["gap_type"][..., 2], 0
        ).mean()
    return row


def interaction(g, sp):
    """Paired difference in readout effects when changing blocker timing."""
    ref, mode = branch_ref(g, sp if sp != POOLED else "confirm")
    row = dict(group=g, split=sp)
    for k in ("safe", "hit", "dynamic", "dynamic_overlap"):
        effects = []
        for motion in MOTIONS:
            off = metrics(data(ref, sp, mode, motion, "moving"))[k]
            on = metrics(data(g, sp, "on", motion, "moving"))[k]
            effects.append(100 * (on.astype(float) - off))
        diff = effects[1] - effects[0]
        row[k + "_pp"] = diff.mean()
        row[k + "_lo"], row[k + "_hi"] = ci(diff, sp, "moving")
    return row


def build():
    verified = []
    for job in review_jobs():
        old, new = load(job)
        verified.append(
            dict(
                group=job[0],
                seed=job[1],
                split=job[2],
                mode=job[3],
                n=len(new["outcome"]),
                map_hash=new["map_hash"],
                weights=new["weights"],
            )
        )
    write("verified", verified)
    print(len(verified), sum(x["n"] for x in verified), flush=True)
    movement, branches, against, extra, seeds, examples, diagnostics = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for g, sp, m in ARM:
        if sp == "val":
            continue
        for scene in SCENES:
            a, b = [data(g, sp, m, motion, scene) for motion in MOTIONS]
            movement.append(
                compare(a, b, sp, scene, "whole_to_continuous", g, m, "both")
            )
            for motion, d in zip(MOTIONS, (a, b)):
                for i in range(3):
                    row = dict(
                        group=g,
                        mode=m,
                        split=sp,
                        layout=scene,
                        motion=motion,
                        seed=i,
                        n=d["outcome"].shape[1],
                    )
                    row.update({k: 100 * v[i].mean() for k, v in metrics(d).items()})
                    seeds.append(row)
    for motion in MOTIONS:
        for sp in (*SETS, POOLED):
            for g in BRANCHES:
                ref, mode = branch_ref(g, sp if sp != POOLED else "confirm")
                for scene in ("moving",) if sp == POOLED else SCENES:
                    off = data(ref, sp, mode, motion, scene)
                    on = data(g, sp, "on", motion, scene)
                    if g != "Joint" and mode == "off":
                        base = data("prefix", sp, "on", motion, scene)
                        assert all(np.array_equal(off[k], base[k]) for k in off)
                    branches.append(
                        compare(off, on, sp, scene, "off_to_on", g, "on", motion)
                    )
                    against.append(
                        compare(
                            data("R00", sp, "on", motion, scene),
                            on,
                            sp,
                            scene,
                            "R00_to_on",
                            g,
                            "on",
                            motion,
                        )
                    )
        for m in EXTRA:
            extra.append(
                compare(
                    data("HC1", "test", "on", motion, "moving"),
                    data("HC1", "test", m, motion, "moving"),
                    "test",
                    "moving",
                    "on_to_control",
                    "HC1",
                    m,
                    motion,
                )
            )
        for g in GROUPS:
            r = [load((g, i, "test", "on"))[MOTIONS.index(motion)] for i in range(3)]
            if "diagnostics" not in r[0]:
                continue
            for window in WINDOWS:
                v = sum(
                    d["diagnostics"][window][256:].double().sum(0).numpy() for d in r
                )
                diagnostics.append(
                    dict(
                        group=g,
                        motion=motion,
                        window=window,
                        n=int(v[0]),
                        **dict(zip(STAT, v[1:] / max(1, v[0]))),
                    )
                )
    write("交互效应", [interaction(g, sp) for g in BRANCHES for sp in (*SETS, POOLED)])
    for g, m in [*((g, "on") for g in GROUPS), ("HC1", "off"), ("Joint", "off")]:
        a, b = [data(g, POOLED, m, motion, "moving") for motion in MOTIONS]
        movement.append(
            compare(a, b, POOLED, "moving", "whole_to_continuous", g, m, "both")
        )
    write(
        "HAN直接对照",
        [
            compare(
                data(ref, sp, "on", "continuous", "moving"),
                data(g, sp, "on", "continuous", "moving"),
                sp,
                "moving",
                ref + "_to_" + g,
                g,
                "on",
                "continuous",
            )
            for ref, g in (
                ("HC1", "Lag3"),
                ("HC1", "HB1"),
                ("FF0", "Lag3"),
                ("GRU0", "Lag3"),
            )
            for sp in (*SETS, POOLED)
        ],
    )
    for sp in SETS:
        for seed in range(3):
            for i in range(256):
                row = dict(split=sp, seed=seed, map=i)
                for m in ("off", "on"):
                    for motion in MOTIONS:
                        d = data("HC1", sp, m, motion, "moving")
                        key = motion + "_" + m + "_"
                        row[key + "outcome"] = EVENTS[d["outcome"][seed, i]]
                        for k in ("gap", "first_time", "first_phase", "peak_force"):
                            row[key + k] = d[k][seed, i]
                        row[key + "dynamic_gap"] = d["gap_type"][seed, i, 2]
                examples.append(row)
    for name, rows in zip(
        (
            "移动方式对照",
            "开关配对",
            "相对R00",
            "HC1干预",
            "逐种子",
            "HC1逐图",
            "动作诊断",
        ),
        (movement, branches, against, extra, seeds, examples, diagnostics),
    ):
        write(name, rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    build()
