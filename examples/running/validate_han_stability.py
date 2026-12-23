"""Checkpoint diagnostics. Never select checkpoints using test episodes."""

from pathlib import Path
import argparse
import csv
import json
import tempfile

import torch
from benchmarl.experiment import Experiment
from examples.running.evaluate_pair_navigation import evaluate, summarize


def assess(folder, seed, count, frames, layouts):
    with tempfile.TemporaryDirectory() as tmp:
        matches = sorted(
            folder.glob(
                "checkpoints/checkpoint_*.pt"
                if (folder / "checkpoints").is_dir()
                else "*/checkpoints/checkpoint_*.pt"
            ),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        if not matches:
            raise FileNotFoundError(f"No checkpoints in {folder}")
        if len({p.parent for p in matches}) != 1:
            raise ValueError("Use one run per setting, seed and layout")
        missing = set(frames or []) - {int(p.stem.split("_")[-1]) for p in matches}
        if missing:
            raise FileNotFoundError(f"Missing checkpoint frames {sorted(missing)}")
        if count <= 0 or count % 2:
            raise ValueError("Use an even positive count for paired starts")
        exp = None
        try:
            for path in matches:
                n = int(path.stem.split("_")[-1])
                if frames and n not in frames:
                    continue
                todo = [
                    layout
                    for layout in layouts
                    if not (folder / f"eval_{seed}_{count}_{layout}_{n}.json").exists()
                ]
                if not todo:
                    continue
                if exp is None:
                    exp = Experiment.reload_from_file(
                        str(path), {"save_folder": tmp, "evaluation_episodes": count}
                    )
                else:
                    state = torch.load(path, map_location="cpu", weights_only=False)
                    exp.losses["agents"].load_state_dict(state["loss_agents"])
                for layout in todo:
                    rows = evaluate(
                        exp, "han", layout, count, seed, interventions=False
                    )["han"]
                    metrics = summarize({"han": rows})["han"]
                    metrics["frames"] = n
                    metrics["layout"] = layout
                    metrics["n"] = count
                    metrics["seed"] = seed
                    metrics["mean_steps"] = (
                        sum(row["metrics"]["steps"] for row in rows) / count
                    )
                    metrics["both_cross"] = sum(
                        None not in row["metrics"]["crossing_steps"] for row in rows
                    )
                    metrics["mean_wait"] = (
                        sum(row["metrics"]["max_wait_steps"] for row in rows) / count
                    )
                    out = folder / f"eval_{seed}_{count}_{layout}_{n}.json"
                    out.with_suffix(".tmp").write_text(
                        json.dumps(
                            dict(summary=metrics, checkpoint=str(path), rows=rows)
                        )
                    )
                    out.with_suffix(".tmp").replace(out)
                    print(folder, metrics, flush=True)
        finally:
            if exp is not None:
                exp.close()


def report(root):
    rows = []
    for f in sorted(root.glob("*/*/*/eval_*.json")):
        row = json.loads(f.read_text())["summary"]
        rows.append(
            dict(setting=f.parents[2].name, train_seed=f.parents[1].name, **row)
        )
    if rows:
        with (root / "validation.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
            )
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=6141)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--frames", type=int, nargs="+")
    p.add_argument("--layouts", nargs="+", default=["gate", "blocked"])
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        report(a.root)
    else:
        assess(a.root, a.seed, a.count, a.frames, a.layouts)
