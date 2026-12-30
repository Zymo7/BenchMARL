"""Export per-map paired outcomes and per-policy totals from recorded rollouts."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cue_response(rows):
    """Count pairs that change first crosser when only the cue changes."""
    if rows[0]["priority"] is None:
        return None, None, None
    changed = both_correct = both_safe_correct = 0
    for left, right in zip(rows[::2], rows[1::2]):
        if (
            left["goals"] != right["goals"]
            or left["positions"][4] != right["positions"][4]
            or left["priority"] == right["priority"]
        ):
            raise ValueError("History pairs must match at decision time")
        first = []
        for row in (left, right):
            a, b = row["metrics"]["crossing_steps"]
            if a != b:
                first.append(0 if b is None or (a is not None and a < b) else 1)
        changed += len(set(first)) == 2
        correct = all(r["metrics"]["correct_order"] for r in (left, right))
        both_correct += correct
        both_safe_correct += correct and all(
            r["metrics"]["safe"] for r in (left, right)
        )
    return changed, both_correct, both_safe_correct


def report(paths, output):
    totals, paired = [], []
    for path in paths:
        data = json.loads(path.read_text())
        results = data["results"]
        frames = {
            int(Path(p).stem.split("_")[-1]) for p in data["checkpoints"].values()
        }
        if len(frames) != 1:
            raise ValueError("Cannot compare different frame budgets")
        run = dict(layout=data["layout"], frames=frames.pop(), eval_seed=data["seed"])
        for i, ref in enumerate(results["han"]):
            row = dict(**run, map_id=i, priority=ref["priority"])
            for name, rows in results.items():
                entry = rows[i]
                if (entry["goals"], entry["positions"][0], entry["priority"]) != (
                    ref["goals"],
                    ref["positions"][0],
                    ref["priority"],
                ):
                    raise ValueError(f"Unmatched episode {path}, {name}, {i}")
                # Individual completion latches, so the two minima may occur
                # on different steps. Keep the continuous distance for audits.
                row[f"{name}_worst_closest_distance"] = max(
                    min(math.dist(p[a], goal) for p in entry["positions"])
                    for a, goal in enumerate(entry["goals"])
                )
                row[f"{name}_intervention_step"] = entry.get("intervention_step")
                m = entry["metrics"]
                for key, value in m.items():
                    row[f"{name}_{key}"] = value
                row[f"han_minus_{name}"] = int(ref["metrics"]["safe"]) - int(m["safe"])
            paired.append(row)
        for name, rows in results.items():
            metrics = [r["metrics"] for r in rows]

            def average(key):
                vals = [m[key] for m in metrics if m[key] is not None]
                return round(mean(vals), 3) if vals else None

            counts = data["summary"][name]
            changed, correct, safe_correct = cue_response(rows)
            totals.append(
                dict(
                    **run,
                    policy=name,
                    n=len(rows),
                    safe=counts["safe"],
                    left_first=sum(
                        a is not None and (b is None or a < b)
                        for a, b in (m["crossing_steps"] for m in metrics)
                    ),
                    right_first=sum(
                        b is not None and (a is None or b < a)
                        for a, b in (m["crossing_steps"] for m in metrics)
                    ),
                    arrived=counts["arrived"],
                    peer_collision=counts["peer_collision"],
                    obstacle_collision=counts["obstacle_collision"],
                    timeout=counts["timeout"],
                    deadlock=counts["deadlock"],
                    recovered=counts["recovered"],
                    mean_recovery_steps=average("recovery_steps"),
                    mean_max_wait=average("max_wait_steps"),
                    mean_reversals=average("role_reversals"),
                    mean_safe_steps=round(
                        mean(m["steps"] for m in metrics if m["safe"]), 2
                    )
                    if counts["safe"]
                    else None,
                    pairs_switched=changed,
                    pairs_correct=correct,
                    pairs_safe_correct=safe_correct,
                    correct_order=counts.get("correct_order"),
                    safe_correct=counts.get("safe_correct"),
                    han_only_safe=len(counts.get("han_only_safe", [])),
                    other_only_safe=len(counts.get(name + "_only_safe", [])),
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", totals)
    write_csv(output / "paired.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report(args.files, args.output)
