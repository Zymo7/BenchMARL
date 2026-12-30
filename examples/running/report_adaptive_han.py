"""Aggregate matched R4 runs, retaining seed-level results and gate diagnostics."""

import argparse
import csv
from statistics import mean, pstdev

from pathlib import Path

from examples.running.evaluate_joint_han import TESTS, read, report, select
from examples.running.report_pair_navigation import write_csv


def gate_stats(rows):
    phases = {"approach": [], "gate": [], "exit": []}
    values = []
    for row in rows:
        for j, pair in enumerate(row["retention"]):
            # Commit t uses the observation before the t-th physics step.
            pos = row["positions"][4 * j + 3]
            for i, v in enumerate(pair):
                x = pos[i][0] * (1 - 2 * i)
                phase = "approach" if x < -0.45 else "exit" if x > 0.45 else "gate"
                phases[phase].append(v)
                values.append(v)
    return dict(
        mean=mean(values),
        std=pstdev(values),
        minimum=min(values),
        maximum=max(values),
        **{k: mean(v) if v else None for k, v in phases.items()},
    )


def summarize_runs(root, seeds):
    combined = []
    diagnostics = []
    for seed in seeds:
        folder = root / str(seed)
        report(folder, ("0.90", "adaptive"))
        with (folder / "summary.csv").open(encoding="utf-8-sig") as f:
            combined.extend(dict(seed=seed, **r) for r in csv.DictReader(f))
        for task in ("gate", "history", "blocked"):
            for split in ("final", "selected"):
                n = (
                    501760
                    if split == "final"
                    else select(
                        folder, "adaptive", "gate" if task == "blocked" else task
                    )
                )
                rows = [
                    r
                    for test, _ in TESTS
                    for r in read(folder, "adaptive", task, n, test)["rows"]
                ]
                result = dict(
                    seed=seed, layout=task, split=split, frames=n, **gate_stats(rows)
                )
                result["n"] = len(rows)
                result["safe"] = sum(r["metrics"]["safe"] for r in rows)
                for label in ("initial", "mean"):
                    result[label + "_retention"] = rows[0][label + "_retention"]
                    result[label + "_safe"] = sum(
                        r[label + "_metrics"]["safe"] for r in rows
                    )
                    for key in ("wins", "losses"):
                        result[label + "_" + key] = sum(
                            (r["metrics"]["safe"] - r[label + "_metrics"]["safe"])
                            == (1 if key == "wins" else -1)
                            for r in rows
                        )
                diagnostics.append(result)
    write_csv(root / "by_seed.csv", combined)
    write_csv(root / "gate_stats.csv", diagnostics)
    summary = []
    for task in ("gate", "history", "blocked"):
        for split in ("final", "selected"):
            for model in ("0.90", "adaptive"):
                subset = [
                    r
                    for r in combined
                    if (r["layout"], r["split"], r["retention"]) == (task, split, model)
                ]
                row = dict(layout=task, split=split, model=model, seeds=len(seeds))
                for key in (
                    "n",
                    "safe",
                    "arrived",
                    "timeout",
                    "peer_collision",
                    "obstacle_collision",
                    "deadlock",
                    "recovered",
                    "correct_order",
                    "safe_correct",
                    "pairs_switched",
                    "pairs_safe_correct",
                ):
                    row[key] = (
                        sum(int(r[key]) for r in subset) if subset[0][key] else None
                    )
                summary.append(row)
    write_csv(root / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    summarize_runs(args.root, args.seeds)
