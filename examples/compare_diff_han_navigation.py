"""Compare static and ABCD-residual PPO policies on single-agent navigation.

Default: run the two matched LiDAR models, training seed 0 and three obstacles.
Use --case to run an individual model, e.g. --case residual 3 0.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_navigation_moving_obstacle import CLEARANCE

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("static", "residual", "abc", "abcd", "mlp")


def observation_options(args):
    return [
        "--obs-mode", args.obs_mode, "--n-lidar-rays", str(args.n_lidar_rays),
        "--nearest-k", str(args.nearest_k),
    ]


def report_name(args):
    return f"evaluation_{args.frames}_{args.count}_s{args.test_seed}_gap{args.endpoint_clearance:g}.json"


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
    parser = nav.build_parser()
    parser.set_defaults(**nav.LIDAR_REWARDS)
    options = parser.parse_args(
        [
            "--actor",
            actor,
            "--han-d-scale",
            str(int(variant in ("abcd", "residual"))),
            "--han-base-mode",
            variant if variant in ("static", "residual") else "legacy",
            *observation_options(args),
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
            "--no-final-videos",
            "--save-folder",
            str(folder),
        ]
    )
    options.exclude_buffer_from_checkpoint = True
    task = nav.make_task(options)
    ckpt = last_checkpoint(folder)
    if ckpt is None:
        nav.main(options)
    else:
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
            or exp.task.config != task.config
            or exp.model_config != nav.make_actor_config(options)
        ):
            exp.close()
            raise ValueError(f"{ckpt} does not match case {args.case}")
        try:
            if frames_at(ckpt) < args.frames:
                nav.run_experiment(exp, options)
        finally:
            exp.close()
    ckpt = last_checkpoint(folder) or ckpt
    if ckpt is None or frames_at(ckpt) != args.frames:
        raise RuntimeError(f"Expected a {args.frames}-frame checkpoint in {folder}")
    report = folder / report_name(args)
    if not report.exists():
        scores = evaluate(ckpt, args.count, args.test_seed, args.endpoint_clearance)
        tmp = report.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(
            checkpoint=str(ckpt), test_seed=args.test_seed,
            endpoint_clearance=args.endpoint_clearance, task=task.config,
            scores=scores,
        ), indent=2))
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
    p.add_argument("--obs-mode", choices=["lidar", "nearest", "nearest_k"], default="lidar")
    p.add_argument("--n-lidar-rays", type=int, default=16)
    p.add_argument("--nearest-k", type=int, default=3)
    p.add_argument("--test-seed", type=int, default=20261211)
    p.add_argument("--endpoint-clearance", type=float, default=CLEARANCE)
    p.add_argument("--case", nargs=3, metavar=("VARIANT", "N_OBSTACLES", "SEED"))
    args = p.parse_args()
    sensor_tag = {
        "lidar": f"lidar{args.n_lidar_rays}",
        "nearest": "nearest",
        "nearest_k": f"nearest_k{args.nearest_k}",
    }[args.obs_mode]
    args.output = args.output.resolve() / f"{sensor_tag}_enn_reward"
    if args.frames <= 0 or args.frames % 6000:
        p.error("--frames must be a positive multiple of 6000")
    if min(args.n_lidar_rays, args.nearest_k, args.count, args.jobs) <= 0:
        p.error("ray count, nearest-k, layout count and jobs must be positive")
    if not 0 <= args.endpoint_clearance < float("inf"):
        p.error("endpoint clearance must be finite and nonnegative")
    if args.case:
        if args.case[0] not in VARIANTS or args.case[1] not in ("0", "3"):
            p.error("expected static/residual/abc/abcd/mlp and 0/3 obstacles")
        print(run_case(args))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [(variant, "3", "0") for variant in ("static", "residual")]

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
            str(args.output.parent),
            *observation_options(args),
            "--test-seed", str(args.test_seed),
            "--endpoint-clearance", str(args.endpoint_clearance),
            "--frames",
            str(args.frames),
            "--count",
            str(args.count),
        ]
        with (args.output / f"{name}.log").open("a") as log:
            subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        report = args.output / name / report_name(args)
        return name, json.loads(report.read_text())

    rows = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, result in pool.map(worker, cases):
            rows[name] = result
            print(f"Finished {name}", flush=True)
    (args.output / f"comparison_{report_name(args)}").write_text(
        json.dumps(rows, indent=2)
    )


if __name__ == "__main__":
    main()
