"""Verify and summarize paired endpoint and substep outcomes without training."""

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .evaluate import (
    EXTRA,
    REF,
    REVIEW,
    SETS,
    STAT,
    WINDOWS,
    compare_archive,
    archive_target,
    review_jobs,
    target,
    weights,
)
from .world import BRANCHES, REWARDS, ROOT

GROUPS = (*REF, *REWARDS, "prefix", *BRANCHES)
SCENES = ("static", "moving", "both")
TYPES = ("peer", "fixed", "dynamic")
EVENTS = ("safe", "hit", "timeout")
TABLE = REVIEW / "tables"
ARM = list(dict.fromkeys((g, sp, m) for g, _, sp, m in review_jobs()))


def write(name, rows):
    TABLE.mkdir(exist_ok=True, parents=True)
    with (TABLE / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(rows[0]))
        csvout.writeheader()
        for row in rows:
            csvout.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def read(name):
    with (TABLE / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def get(group, seed, split, mode="on"):
    job = group, seed, split, mode
    raw = torch.load(target(*job), map_location="cpu", weights_only=True)
    compare_archive(raw, archive_target(*job))
    assert tuple(raw[k] for k in ("group", "seed", "split", "mode")) == job
    assert (
        raw["weights"] == hashlib.sha256(weights(group, seed).read_bytes()).hexdigest()
    )
    spec = json.loads((ROOT / "maps/manifest.json").read_text())[split]
    assert raw["map_hash"] == spec["hash"]
    assert len(raw["outcome"]) == spec["count"]
    for k, x in raw.items():
        if torch.is_tensor(x):
            assert x.isfinite().all(), (job, k)
            raw[k] = x.numpy()
    x = raw["endpoint_outcome"]
    y = raw["outcome"]
    hit = y == 1
    assert np.array_equal(
        y, np.where(raw["gap"] <= 0.005, 1, np.where(raw["complete"], 0, 2))
    )
    assert np.array_equal(hit, raw["first_time"] >= 1)
    assert np.array_equal(hit, raw["first_phase"] >= 0)
    assert np.array_equal(hit, raw["first_agents"].any(-1))
    assert np.array_equal(hit, raw["first"].any(-1))
    assert np.array_equal(raw["gap_type"] <= 0.005, raw["hits"])
    assert np.array_equal(raw["gap_type"].min(1), raw["gap"])
    assert not raw["hits"][: len(y) // 2, 2].any()
    assert not np.any((x != y) & ~hit)
    assert np.all(raw["first_time"] <= raw["time"])
    assert np.all(raw["first_time"][x == 1] <= raw["endpoint_first_time"][x == 1])
    assert np.all(raw["gap"] <= raw["control_gap"]) and np.all(
        raw["control_gap"] <= raw["endpoint_gap"]
    )
    assert not np.any((raw["peak_force"] > 0) & ~hit)
    assert np.array_equal(raw["peak_force"] > 0, raw["force_step"] > 0)
    return raw


@lru_cache(None)
def series(group, split, mode="on"):
    raw = [get(group, s, split, mode) for s in range(3)]
    return {
        k: np.stack([d[k] for d in raw])
        for k, v in raw[0].items()
        if isinstance(v, np.ndarray)
    }


def subset(data, scene, seed=None):
    n = data["outcome"].shape[1] // 2
    rows = slice(None) if seed is None else slice(seed, seed + 1)
    cols = {"static": slice(n), "moving": slice(n, 2 * n), "both": slice(2 * n)}[scene]
    return {k: arr[rows, cols] for k, arr in data.items()}


def summary(group, split, mode, scene, seed=None):
    d = subset(series(group, split, mode), scene, seed)
    old, y = d["endpoint_outcome"], d["outcome"]
    new = (old != 1) & (y == 1)
    force = d["peak_force"] > 0
    overlap = d["gap"] < 0
    row = dict(
        split=split,
        layout=scene,
        group=group,
        mode=mode,
        seed="all" if seed is None else seed,
        n=y.size,
    )
    for k, name in enumerate(EVENTS):
        for prefix, values in (("old_", old), ("", y)):
            score = 100 * (values == k).mean(1)
            row[prefix + name] = score.mean()
            row[prefix + name + "_n"] = (values == k).sum()
            row[prefix + name + "_sd"] = score.std(ddof=1) if seed is None else ""
        row[name + "_pp"] = row[name] - row["old_" + name]
    row.update(
        new_hits=new.sum(),
        lost_safe=(new & (old == 0)).sum(),
        lost_timeout=(new & (old == 2)).sum(),
        new_pre=((old != 1) & (d["control_gap"] <= 0.005)).sum(),
        new_internal=((d["control_gap"] > 0.005) & (y == 1)).sum(),
        new_overlap=(new & overlap).sum(),
        new_force=(new & force).sum(),
        overlap=100 * overlap.mean(),
        with_force=100 * force.mean(),
        overlap_n=overlap.sum(),
        force_n=force.sum(),
        force_no_overlap=(force & ~overlap).sum(),
        overlap_no_force=(overlap & ~force).sum(),
        only_margin=((y == 1) & ~overlap).sum(),
        first_earlier=((old == 1) & (d["first_time"] < d["endpoint_first_time"])).sum(),
        first_parked=d["first_parked"].sum(),
        completed=100 * d["complete"].mean(),
        median_gap=np.median(d["gap"]),
        p05_gap=np.percentile(d["gap"], 5),
        mean_penetration=np.maximum(0, -d["gap"]).mean(),
        mean_peak_force=d["peak_force"].mean(),
    )
    assert (
        row["new_hits"]
        == row["new_pre"] + row["new_internal"]
        == row["lost_safe"] + row["lost_timeout"]
    )
    for i, key in enumerate(TYPES):
        for category in ("first", "hits"):
            flag = d[category][..., i]
            row[category + "_" + key] = flag.sum()
            row["old_" + category + "_" + key] = d["endpoint_" + category][..., i].sum()
            row["new_" + category + "_" + key] = (new & flag).sum()
    row["multiple_first"] = (d["first"].sum(-1) > 1).sum()
    for i in range(7):
        row[f"phase{i}"] = (d["first_phase"] == i).sum()
        row[f"new_phase{i}"] = ((d["first_phase"] == i) & new).sum()
    return row


@lru_cache(None)
def draws(stratum):
    # One column per test map. Keep all three training seeds paired on each map.
    # Independent draws for each split and layout, with equal layout weights.
    rng = np.random.default_rng(14054 + stratum)
    return (
        rng.multinomial(256, np.full(256, 1 / 256), size=10000).astype(np.float32) / 256
    )


def interval(diff, split, scene):
    x = diff.mean(0).reshape(-1, 256)
    start = SETS.index(split) * 2 + int(scene == "moving")
    reps = sum(
        draws(start + i) @ row.astype(np.float32) for i, row in enumerate(x)
    ) / len(x)
    return np.percentile(reps, [2.5, 97.5])


def scores(data):
    x = data["outcome"]
    return dict(
        safe=x == 0,
        hit=x == 1,
        timeout=x == 2,
        dynamic=data["hits"][..., 2],
        fixed=data["hits"][..., 1],
        peer=data["hits"][..., 0],
        overlap=data["gap"] < 0,
        force=data["peak_force"] > 0,
        old_safe=data["endpoint_outcome"] == 0,
        old_hit=data["endpoint_outcome"] == 1,
    )


def paired(ref, g, sp, scene, source="on", mode="on"):
    original = subset(series(ref, sp, source), scene)
    candidate = subset(series(g, sp, mode), scene)
    a, b = scores(original), scores(candidate)
    row = dict(
        split=sp,
        layout=scene,
        reference=ref,
        ref_mode=source,
        candidate=g,
        mode=mode,
        n=a["safe"].size,
    )
    for name, x in a.items():
        diff = 100 * (b[name].astype(float) - x)
        row[name + "_pp"] = diff.mean()
        row[name + "_sd"] = diff.mean(1).std(ddof=1)
        for j, v in enumerate(diff.mean(1)):
            row[name + str(j)] = v
        if name in ("safe", "hit", "dynamic", "overlap") and (
            g in BRANCHES or g == "R00"
        ):
            row[name + "_lo"], row[name + "_hi"] = interval(diff, sp, scene)
        elif name in ("safe", "hit", "dynamic", "overlap"):
            row[name + "_lo"] = row[name + "_hi"] = ""
    for pre in ("", "old_"):
        x = original["endpoint_outcome" if pre else "outcome"]
        y = candidate["endpoint_outcome" if pre else "outcome"]
        for i, from_name in enumerate(EVENTS):
            for j, to_name in enumerate(EVENTS):
                row[pre + from_name + "_to_" + to_name] = ((x == i) & (y == j)).sum()
    for name, x, y in [("saved", a, b), ("lost", b, a)]:
        previous = x["old_hit"] & y["old_safe"]
        now = x["hit"] & y["safe"]
        row[name + "_retained"] = (previous & now).sum()
        row[name + "_now_both_hit"] = (previous & y["hit"]).sum()
        row[name + "_emerged"] = (~previous & now).sum()
        for metric in ("dynamic", "overlap", "force"):
            row[name + "_" + metric] = (x[metric] & ~y[metric]).sum()
    row["peak_force_delta"] = (candidate["peak_force"] - original["peak_force"]).mean()
    row["penetration_delta"] = (
        np.maximum(0, -candidate["gap"]) - np.maximum(0, -original["gap"])
    ).mean()
    return row


def branch_ref(g, sp):
    # Frozen residuals contribute exactly zero in off mode. Off runs omitted
    # by the historical design share the identical static prefix checkpoint.
    return (g, "off") if (g, sp, "off") in ARM else ("prefix", "on")


def diagnostics():
    rows = []
    for g in GROUPS:
        if g in REF:
            continue
        for scene in SCENES:
            sl = {
                "static": slice(256),
                "moving": slice(256, None),
                "both": slice(None),
            }[scene]
            for window in WINDOWS:
                data = np.stack(
                    [
                        get(g, s, "test")["diagnostics"][window][sl]
                        .double()
                        .sum(0)
                        .numpy()
                        for s in range(3)
                    ]
                )
                for j, v in enumerate([*data, data.sum(0)]):
                    row = dict(
                        group=g,
                        layout=scene,
                        window=window,
                        seed=j if j < 3 else "all",
                        agent_steps=int(v[0]),
                    )
                    row.update(dict(zip(STAT, v[1:] / max(1, v[0]))))
                    rows.append(row)
    return rows


def check_frozen():
    checks = []
    for seed in range(3):
        base = torch.load(
            weights("prefix", seed), weights_only=True, map_location="cpu"
        )["actor"]
        for g in BRANCHES:
            if g == "Joint":
                continue
            state = torch.load(weights(g, seed), weights_only=True, map_location="cpu")
            assert all(torch.equal(state[k], v) for k, v in base.items())
            for sp in SETS:
                ref, mode = branch_ref(g, sp)
                if mode == "off":
                    a = get("prefix", seed, sp)
                    b = get(g, seed, sp, mode)
                    for k, v in a.items():
                        if isinstance(v, np.ndarray):
                            np.testing.assert_array_equal(
                                v, b[k], err_msg=f"{g} {seed} {sp} {k}"
                            )
                checks.append(
                    dict(
                        group=g,
                        seed=seed,
                        split=sp,
                        static_parameters_equal=True,
                        reference=ref,
                        mode=mode,
                        rollout_matched="yes" if mode == "off" else "prefix_used",
                    )
                )
    write("frozen_checks", checks)


def cases():
    rows = []
    for sp in SETS:
        a, b = series("HC1", sp, "off"), series("HC1", sp)
        for seed in range(3):
            for idx in range(512):
                r = dict(
                    split=sp,
                    layout="moving" if idx >= 256 else "static",
                    seed=seed,
                    map=idx % 256,
                )
                for mode, raw in (("off", a), ("on", b)):
                    for key in (
                        "endpoint_outcome",
                        "outcome",
                        "endpoint_gap",
                        "gap",
                        "control_gap",
                        "first_time",
                        "first_phase",
                        "peak_force",
                        "force_step",
                    ):
                        v = raw[key][seed, idx]
                        r[mode + "_" + key] = EVENTS[int(v)] if "outcome" in key else v
                    r[mode + "_first"] = "+".join(
                        t for t, h in zip(TYPES, raw["first"][seed, idx]) if h
                    )
                    for i, t in enumerate(TYPES):
                        r[mode + "_gap_" + t] = raw["gap_type"][seed, idx, i]
                rows.append(r)
    return rows


def sensitivity():
    rows = []
    for sp in SETS:
        for scene in SCENES:
            for g in ("R00", "HC1", "Joint", "FF1", "GRU1", "Lag3"):
                # R00 is compared against prefix for context, not ablated.
                ref, mode = branch_ref(g, sp) if g in BRANCHES else ("prefix", "on")
                a = subset(series(ref, sp, mode), scene)
                b = subset(series(g, sp), scene)
                for rule in ("force", "overlap", 0.0, 0.005, 0.01, 0.02, 0.03, 0.05):

                    def hit(data):
                        if rule == "force":
                            return data["peak_force"] > 0
                        if rule == "overlap":
                            return data["gap"] < 0
                        return data["gap"] <= rule

                    x, y = hit(a), hit(b)
                    xs, ys = a["complete"] & ~x, b["complete"] & ~y
                    rows.append(
                        dict(
                            split=sp,
                            layout=scene,
                            reference=ref,
                            ref_mode=mode,
                            candidate=g,
                            criterion=rule,
                            n=x.size,
                            ref_hit_n=x.sum(),
                            hit_n=y.sum(),
                            hit=100 * y.mean(),
                            safe=100 * ys.mean(),
                            safe_n=ys.sum(),
                            safe_pp=100 * (ys.mean() - xs.mean()),
                            hit_pp=100 * (y.mean() - x.mean()),
                            avoided=(x & ~y).sum(),
                            added=(~x & y).sum(),
                        )
                    )
    return rows


def in_distribution():
    # Supplementary pooled description only. Test and confirm are resampled
    # independently. Held-out layouts retain their own estimand.
    rows = []
    for g in BRANCHES:
        for scene in ("static", "moving"):
            row = dict(candidate=g, layout=scene, n=1536)
            for i, sp in enumerate(("test", "confirm")):
                ref, mode = branch_ref(g, sp)
                a = scores(subset(series(ref, sp, mode), scene))
                b = scores(subset(series(g, sp), scene))
                for metric in ("safe", "hit", "dynamic", "overlap", "force"):
                    diff = b[metric].astype(int) - a[metric]
                    k = metric + "_net"
                    row[k] = row.get(k, 0) + diff.sum()
                    row[metric + "_pp"] = 100 * row[k] / row["n"]
                    vals = draws(2 * i + int(scene == "moving")) @ diff.mean(0).astype(
                        np.float32
                    )
                    key = metric + "_samples"
                    if not i:
                        row[key] = vals
                    else:
                        pooled = (row.pop(key) + vals) * 50
                        row[metric + "_lo"], row[metric + "_hi"] = np.percentile(
                            pooled, [2.5, 97.5]
                        )
            rows.append(row)
    return rows


def reader_tables(totals, branches):
    names = dict(
        test="主测试", confirm="同分布复核", unseen="新布局复核", val="末版验证"
    )
    scenes = dict(static="静态障碍", moving="运动障碍", both="两类合计")
    rows = []
    for a in totals:
        row = {
            "评估集": names[a["split"]],
            "场景": scenes[a["layout"]],
            "模型": a["group"],
            "执行方式": a["mode"],
            "回合数": a["n"],
        }
        for label, k in (
            ("安全到达", "safe"),
            ("碰撞", "hit"),
            ("无碰撞超时", "timeout"),
        ):
            row["原" + label + "率(%)"] = a["old_" + k]
            row["新" + label + "率(%)"] = a[k]
            row[label + "率变化(百分点)"] = a[k + "_pp"]
            row["原" + label + "数"] = a["old_" + k + "_n"]
            row["新" + label + "数"] = a[k + "_n"]
        for label, k in (
            ("原安全现碰撞", "lost_safe"),
            ("原超时现碰撞", "lost_timeout"),
            ("新增碰撞中有接触力", "new_force"),
            ("新增碰撞中动障首撞", "new_first_dynamic"),
            ("新增碰撞中静障首撞", "new_first_fixed"),
            ("新增碰撞中同伴首撞", "new_first_peer"),
            ("新口径下发生重叠", "overlap_n"),
            ("新口径下检测到接触力", "force_n"),
        ):
            row[label] = a[k]
        rows.append(row)
    write("修正前后对照", rows)
    rows = []
    for a in branches:
        r = {
            "评估集": names[a["split"]],
            "场景": scenes[a["layout"]],
            "模型": a["candidate"],
            "参照": a["reference"] + "_" + a["ref_mode"],
            "配对回合": a["n"],
        }
        for k, label in (
            ("safe", "安全到达率"),
            ("hit", "碰撞率"),
            ("dynamic", "动障碰撞率"),
            ("overlap", "重叠率"),
        ):
            r[label + "差(百分点)"] = a[k + "_pp"]
            r[label + "差95%区间下限"] = a[k + "_lo"]
            r[label + "差95%区间上限"] = a[k + "_hi"]
        for k, label in (
            ("hit_to_safe", "碰撞转安全"),
            ("safe_to_hit", "安全转碰撞"),
            ("timeout_to_safe", "超时转安全"),
            ("safe_to_timeout", "安全转超时"),
            ("saved_dynamic", "消除动障碰撞"),
            ("lost_dynamic", "新增动障碰撞"),
            ("saved_force", "消除物理接触力"),
            ("lost_force", "新增物理接触力"),
        ):
            r[label] = a[k]
        for s in range(3):
            r[f"种子{s}安全到达率差(百分点)"] = a["safe" + str(s)]
        rows.append(r)
    write("开关配对对照", rows)


def verify():
    verified = []
    for job in review_jobs():
        d = get(*job)
        verified.append(
            dict(
                zip(("group", "seed", "split", "mode"), job),
                episodes=len(d["outcome"]),
                old_reproduced=True,
                model_hash=d["weights"],
                map_hash=d["map_hash"],
                sha256=hashlib.sha256(target(*job).read_bytes()).hexdigest(),
            )
        )
    assert len(verified) == 261 and sum(r["episodes"] for r in verified) == 127872
    for line in (ROOT / "training.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    check_frozen()
    for m in EXTRA[3:]:
        assert np.array_equal(
            series("HC1", "test", "on")["onset"], series("HC1", "test", m)["onset"]
        )
    for mode in ("on", "off"):
        d = get("HC1", 1, "test", mode)
        assert d["outcome"][308] == 1
        assert d["first_time"][308] == (47 if mode == "on" else 46)
        assert d["first_phase"][308] == (0 if mode == "on" else 5)
        assert d["first"][308, 2] and d["first_agents"][308, 2]
        np.testing.assert_allclose(
            d["gap"][308], -0.03018764 if mode == "on" else -0.03433, atol=5e-6
        )
    write("verified", verified)
    print(
        f"Verified {len(verified)} batches. All 127872 archived endpoint outcomes, paths, gaps, durations and first collisions match."
    )


def build():
    torch.set_num_threads(1)
    verify()
    args = [(g, sp, m, scene) for g, sp, m in ARM for scene in SCENES]
    totals = [summary(*a) for a in args]
    write("outcomes", totals)
    write("seeds", [summary(*a, s) for a in args for s in range(3)])
    write("diagnostics", diagnostics())
    write("sensitivity", sensitivity())
    write("in_distribution", in_distribution())
    write("HC1_paired_maps", cases())
    branches = []
    for sp in SETS:
        for g in BRANCHES:
            ref, mode = branch_ref(g, sp)
            for scene in SCENES:
                branches.append(paired(ref, g, sp, scene, mode))
    write("read_effects", branches)
    reader_tables(totals, branches)
    write(
        "interventions",
        [
            paired("HC1", "HC1", "test", scene, mode)
            for mode in ("off", *EXTRA)
            for scene in SCENES
        ],
    )
    pairs = (
        [("R00", g) for g in GROUPS if g != "R00"]
        + [("P3old", "R00")]
        + [(g, "HC1") for g in ("FF1", "GRU1", "HA1", "HB1", "HC0", "Lag3")]
    )
    write(
        "comparisons",
        [paired(a, b, sp, scene) for a, b in pairs for sp in SETS for scene in SCENES],
    )
    for r in totals:
        if (
            r["group"] in ("R00", "HC1", "Joint")
            and r["split"] == "test"
            and r["mode"] in ("on", "off")
        ):
            print(
                *(
                    r[k]
                    for k in (
                        "group",
                        "mode",
                        "layout",
                        "n",
                        "old_safe_n",
                        "old_hit_n",
                        "safe_n",
                        "hit_n",
                        "timeout_n",
                        "new_force",
                    )
                )
            )
    print("Tables written", TABLE)


if __name__ == "__main__":
    build()
