"""PPO navigation comparison: 3 seeds x 2 training tasks x 3 actors.

Train the full 3M-frame matrix and evaluate 256 layouts per category:
    python examples/compare_diff_han_navigation.py --jobs 2

Run one 120k-frame pilot:
    python examples/compare_diff_han_navigation.py --case abc 0 0 --frames 120000

With the same output directory, a full run resumes saved checkpoints, including
the pilot, and skips completed evaluations. Frame budgets are per training run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def last_checkpoint(folder):
    checkpoints = folder.glob("*/checkpoints/checkpoint_*.pt")
    return max(checkpoints, key=frames_at, default=None)


def frames_at(checkpoint):
    return int(checkpoint.stem.split("_")[-1])


def run_case(args):
    import torch
    from benchmarl.experiment import Experiment
    from running import run_ippo_enn_navigation_obs_avoidance as nav
    from evaluate_diff_han_navigation import evaluate

    torch.set_num_threads(1)
    variant, obstacles, seed = args.case
    actor = "mlp" if variant == "mlp" else "diff_han"
    folder = args.output / f"{variant}_obs{obstacles}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    options = nav.build_parser().parse_args(
        [
            "--actor",
            actor,
            "--han-d-scale",
            str(int(variant == "abcd")),
            "--mlp-cells",
            "12",
            "--seed",
            seed,
            "--n-static-obstacles",
            obstacles,
            "--max-n-frames",
            str(args.frames),
            "--minibatch-iters",
            "5",
            "--checkpoint-interval",
            str(min(120000, args.frames)),
            "--no-evaluation",
            "--goal-bonus-mode",
            "one_time",
            "--final-reward",
            "1",
            "--agent-collision-penalty",
            "-0.1",
            "--no-final-videos",
            "--save-folder",
            str(folder),
        ]
    )
    options.exclude_buffer_from_checkpoint = True
    ckpt = last_checkpoint(folder)
    if ckpt is None and args.pilot_checkpoint and args.case == ["abc", "0", "0"]:
        ckpt = args.pilot_checkpoint
    if ckpt is None:
        nav.main(options)
    elif frames_at(ckpt) < args.frames:
        options.resume_checkpoint = str(ckpt)
        exp = Experiment.reload_from_file(
            str(ckpt),
            experiment_patch={
                "max_n_frames": args.frames,
                "save_folder": str(folder),
                "exclude_buffer_from_checkpoint": True,
                "checkpoint_interval": min(120000, args.frames),
            },
        )
        if (
            exp.seed != int(seed)
            or exp.task.config["n_static_obstacles"] != int(obstacles)
            or exp.model_config != nav.make_actor_config(options)
        ):
            exp.close()
            raise ValueError(f"{ckpt} does not match case {args.case}")
        nav.run_experiment(exp, options)
    ckpt = last_checkpoint(folder) or ckpt
    if ckpt is None or frames_at(ckpt) != args.frames:
        raise RuntimeError(f"Expected a {args.frames}-frame checkpoint in {folder}")
    report = folder / f"evaluation_{args.frames}_{args.count}.json"
    if not report.exists():
        scores = evaluate(ckpt, args.count)
        tmp = report.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(checkpoint=str(ckpt), scores=scores), indent=2))
        tmp.replace(report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "examples/outputs/diff_han_navigation/formal",
    )
    p.add_argument("--frames", type=int, default=3_000_000)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--pilot-checkpoint", type=Path)
    p.add_argument("--case", nargs=3, metavar=("VARIANT", "N_OBSTACLES", "SEED"))
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.frames <= 0 or args.frames % 6000:
        p.error("--frames must be a positive multiple of 6000")
    if args.case:
        if args.case[0] not in ("abc", "abcd", "mlp") or args.case[1] not in ("0", "3"):
            p.error("expected abc/abcd/mlp and 0/3 obstacles")
        print(run_case(args))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [
        (v, str(o), str(s))
        for s in range(3)
        for o in (0, 3)
        for v in ("mlp", "abc", "abcd")
    ]

    def worker(case):
        v, o, s = case
        name = f"{v}_obs{o}_s{s}"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--case",
            *case,
            "--output",
            str(args.output),
            "--frames",
            str(args.frames),
            "--count",
            str(args.count),
        ]
        if args.pilot_checkpoint:
            cmd.extend(
                ["--pilot-checkpoint", str(args.pilot_checkpoint.resolve(strict=True))]
            )
        with (args.output / f"{name}.log").open("a") as log:
            subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        report = args.output / name / f"evaluation_{args.frames}_{args.count}.json"
        return name, json.loads(report.read_text())

    rows = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, result in pool.map(worker, cases):
            rows[name] = result
            print(f"Finished {name}", flush=True)
    summary = {}
    for v in ("mlp", "abc", "abcd"):
        for o in (0, 3):
            runs = [rows[f"{v}_obs{o}_s{s}"]["scores"] for s in range(3)]
            averages = {}
            for layout, modes in runs[0].items():
                averages[layout] = {}
                for mode in modes:
                    scores = {}
                    for metric in (
                        "safe_arrival",
                        "collision",
                        "timeout",
                        "success_steps",
                    ):
                        values = [run[layout][mode][metric] for run in runs]
                        available = [value for value in values if value is not None]
                        scores[metric] = mean(available) if available else None
                    averages[layout][mode] = scores
            summary[f"{v}_obs{o}"] = averages
    (args.output / "comparison.json").write_text(
        json.dumps(dict(rows=rows, summary=summary), indent=2)
    )


if __name__ == "__main__":
    main()
