"""Compare paired MLP evaluations under root/r{0..4}/gate."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def summarize(root, frames, seed, count, rewards=("r0", "r1", "r2", "r3", "r4")):
    reference = None
    for reward in rewards:
        path = root / reward / "gate" / f"eval_gate_{frames}_{seed}_{count}_mlp.json"
        data = json.loads(path.read_text())
        rows = data["results"]["mlp"]
        maps = [(r["positions"][0], r["goals"]) for r in rows]
        if reference is None:
            reference = maps
        if maps != reference or len(rows) != count:
            raise ValueError(f"Unmatched evaluation {path}")
        metrics = [r["metrics"] for r in rows]
        arrivals = [
            sum(
                any(math.dist(pos[i], goal) < 0.1 for pos in row["positions"])
                for i, goal in enumerate(row["goals"])
            )
            for row in rows
        ]
        crossings = [sum(t is not None for t in m["crossing_steps"]) for m in metrics]
        yield dict(
            frames=frames,
            reward=reward,
            n=count,
            **data["summary"]["mlp"],
            any_cross=sum(c > 0 for c in crossings),
            both_cross=sum(c == 2 for c in crossings),
            left_first=sum(
                a is not None and (b is None or a < b)
                for a, b in (m["crossing_steps"] for m in metrics)
            ),
            right_first=sum(
                b is not None and (a is None or b < a)
                for a, b in (m["crossing_steps"] for m in metrics)
            ),
            mean_episode_steps=round(mean(m["steps"] for m in metrics), 2),
            safe_cross=sum(
                c == 2 and not m["peer_collision"] and not m["obstacle_collision"]
                for c, m in zip(crossings, metrics)
            ),
            mean_worst_closest_distance=round(
                mean(
                    max(
                        min(math.dist(pos[i], goal) for pos in r["positions"])
                        for i, goal in enumerate(r["goals"])
                    )
                    for r in rows
                ),
                4,
            ),
            individual_arrivals=sum(arrivals),
            wait_steps=round(mean(m["max_wait_steps"] for m in metrics), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--frames", type=int, nargs="+", default=[65536, 131072, 196608]
    )
    parser.add_argument("--seed", type=int, default=8123)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--rewards", nargs="+", default=["r0", "r1", "r2", "r3", "r4"])
    args = parser.parse_args()
    rows = [
        r
        for n in args.frames
        for r in summarize(args.root, n, args.seed, args.count, args.rewards)
    ]
    with (args.root / f"reward_comparison_{args.seed}_{args.count}.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
