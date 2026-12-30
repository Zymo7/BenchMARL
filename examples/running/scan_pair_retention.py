"""Evaluate fixed fast-weight retention at each four-step commit, without training."""

import argparse
import json
import tempfile
from pathlib import Path
from benchmarl.experiment import Experiment
from examples.running.evaluate_pair_navigation import evaluate, summarize

RATES = (1.0, 0.99, 0.95, 0.90, 0.80)


def scan(root, layout, frames, seed, count, output):
    folder = root / ("gate" if layout == "blocked" else layout)
    (checkpoint,) = (folder / "han").glob(f"*/checkpoints/checkpoint_{frames}.pt")
    with tempfile.TemporaryDirectory() as tmp:
        exp = Experiment.reload_from_file(
            str(checkpoint),
            {"save_folder": tmp, "evaluation_episodes": count * len(RATES)},
        )
        try:
            results = evaluate(exp, "han", layout, count, seed, retentions=RATES)
        finally:
            exp.close()
    old = folder / f"eval_{layout}_{frames}_{seed}_{count}_mlp_gru_han_encounter.json"
    if old.exists():
        original = json.loads(old.read_text())["results"]["han"]
        if [r["metrics"] for r in original] != [r["metrics"] for r in results["han"]]:
            raise AssertionError(f"Baseline mismatch: {old}")
    summary = summarize(results)
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{layout}_{frames}_{seed}_{count}.json"
    path.write_text(
        json.dumps(
            dict(
                layout=layout,
                count=count,
                seed=seed,
                retentions=RATES,
                checkpoints={"han": str(checkpoint)},
                results=results,
                summary=summary,
            )
        )
    )
    print(path, {k: v["safe"] for k, v in summary.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("layout", choices=["gate", "history", "blocked"])
    p.add_argument("--frames", type=int, default=501760)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for seed, count in [(8123, 32), (9271, 128)]:
        scan(args.root, args.layout, args.frames, seed, count, args.output)
