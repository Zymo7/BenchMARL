"""Aggregate one evaluation protocol and estimate uncertainty over training seeds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(values):
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(5163)
    means = rng.choice(values, (10000, len(values))).mean(1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def aggregate(paths):
    groups = defaultdict(dict)
    common = None
    for path in paths:
        protocol = json.loads((path / "protocol.json").read_text())
        train = protocol["training"]
        cfg = protocol["config"]
        model = train["model"]
        task = train.get("task", {})
        signature = json.dumps(
            {k: v for k, v in train.items() if k not in ("seed", "seconds")},
            sort_keys=True,
        )
        with (path / "summary.csv").open() as f:
            records = list(csv.DictReader(f))
        expected = {
            (event, mode)
            for event in {"normal", *cfg["events"]}
            for mode in {"normal", *cfg["modes"]}
        }
        if {
            (r["event"], r["mode"]) for r in records if r["layout"] == "all"
        } != expected:
            raise ValueError(f"Incomplete evaluations in {path}")
        for row in records:
            if row["layout"] != "all":
                continue
            key = (
                row["map_hash"],
                cfg["agents"],
                cfg["horizon"],
                cfg["split"],
                cfg["onset"],
                cfg["duration"],
                cfg["swarm"],
                cfg["fixed_density"],
            )
            if common is not None and common != key:
                raise ValueError("Mismatched maps, horizon, population or disturbances")
            common = key
            meta = dict(
                model=model["kind"],
                rays=model["rays"],
                history=model["history"],
                encoder=model.get("encoder"),
                width=model.get("width"),
                params=train["parameters"],
                state=train.get("state_scalars"),
                scan_cache=train.get("scan_cache"),
                algorithm=train.get("algorithm"),
                frames=train["frames"],
                risk=task.get("risk_cost"),
                budget=train.get("budget"),
                hard=task.get("hard_fraction"),
                train_disturbance=task.get("disturbance"),
                mix_counts=task.get("mix_counts"),
                train_agents=task.get("n_agents"),
                event=row["event"],
                mode=row["mode"],
                n=int(row["n"]),
                map_hash=row["map_hash"],
            )
            group = groups[(signature, row["event"], row["mode"])]
            if train["seed"] in group:
                raise ValueError("Duplicate seed for this condition")
            group[train["seed"]] = (meta, row)
    for group in groups.values():
        result = next(iter(group.values()))[0].copy()
        result["seeds"] = len(group)
        result["seed_ids"] = " ".join(map(str, sorted(group.keys())))
        for metric in (
            "complete",
            "individual_safe",
            "arrival",
            "safe",
            "collision",
            "timeout",
            "peer",
            "static",
            "dynamic",
            "steps",
            "path",
            "min_gap",
            "batch_p50_ms",
            "batch_p95_ms",
            "initial_gap",
            "late_gap",
            "affected",
            "recovered",
            "censored",
            "recovery_steps",
        ):
            values = [float(row[metric]) for _, row in group.values() if row[metric]]
            result[metric] = np.mean(values) if len(values) == len(group) else None
            if metric in ("safe", "individual_safe", "collision"):
                result[metric + "_low"], result[metric + "_high"] = interval(values)
        if "strict" in next(iter(group.values()))[1]:
            result["strict"] = np.mean(
                [float(row["strict"]) for _, row in group.values()]
            )
        yield result


def smallest(rows, reference):
    """Require successful trials for every seed and the same data/training protocol."""
    if reference["steps"] is None:
        return {}
    keys = (
        "map_hash",
        "event",
        "mode",
        "seed_ids",
        "algorithm",
        "frames",
        "risk",
        "budget",
        "hard",
        "train_disturbance",
        "mix_counts",
        "train_agents",
        "history",
        "rays",
    )
    best = {}
    for row in rows:
        if (
            row["steps"] is None
            or any(row[k] != reference[k] for k in keys)
            or row["safe"] < reference["safe"] - 0.02
            or row["collision"] > reference["collision"] + 0.01
            or row["steps"] > reference["steps"] * 1.05
        ):
            continue
        if row["model"] not in best or row["params"] < best[row["model"]]["params"]:
            best[row["model"]] = row
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--reference",
        help="Unique reference as model:parameter_count, normal condition",
    )
    a = p.parse_args()
    rows = list(aggregate(a.paths))
    if not rows:
        p.error("No completed evaluations")
    if a.reference:
        refs = [
            r
            for r in rows
            if r["event"] == r["mode"] == "normal"
            and f"{r['model']}:{r['params']}" == a.reference
        ]
        if len(refs) != 1 or refs[0]["steps"] is None:
            p.error("Need a unique reference with safe arrivals for every seed")
        best = smallest(rows, refs[0])
        for r in rows:
            r["minimum_equivalent"] = best.get(r["model"]) is r
    with a.output.open("x") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
