"""Train or evaluate ENN and GRU on common swarm navigation maps."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.environments.vmas.swarm_navigation import LAYOUTS
from benchmarl.models import EngramConfig
from compare_enn_factor_table import inspect_checkpoint, mean_or_none
from compare_multi_navigation import MODELS as NAVIGATION_MODELS, record_simulations


MODELS = {
    name: NAVIGATION_MODELS[name]
    for name in ("enn_alpha05", "enn_alpha0", "gru_matched")
}
OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs/ENN_swarm_navigation"
EVENTS = (
    "success",
    "peer_contact",
    "static_contact",
    "dynamic_contact",
    "disconnected",
)


def layout_metrics(env, policy, horizon, seed):
    env.set_seed(seed)
    torch.manual_seed(seed)
    current = env.reset()
    active = torch.ones(env.batch_size, dtype=torch.bool, device=env.device)
    events = {key: torch.zeros_like(active) for key in EVENTS}
    timeout = torch.zeros_like(active)
    steps = torch.zeros_like(active, dtype=torch.long)
    min_clearance = torch.full_like(steps, torch.inf, dtype=torch.float)
    min_margin = torch.full_like(min_clearance, torch.inf)
    gap_width = current["agents", "info", "gap_width"][:, 0, 0].clone()
    for _ in range(horizon):
        transition, current = env.step_and_maybe_reset(policy(current))
        next_td = transition["next"]
        info = next_td["agents", "info"]
        for key, history in events.items():
            history |= active & info[key].squeeze(-1).bool().any(-1)
        timeout |= active & next_td["truncated"].squeeze(-1)
        steps += active
        clearance = info["min_clearance"].squeeze(-1).amin(-1)
        margin = info["connectivity_margin"].squeeze(-1).amin(-1)
        min_clearance = torch.where(
            active, torch.minimum(min_clearance, clearance), min_clearance
        )
        min_margin = torch.where(active, torch.minimum(min_margin, margin), min_margin)
        active &= ~next_td["done"].squeeze(-1)
        if not active.any():
            break
    if active.any():
        raise RuntimeError(
            "Swarm evaluation reached its horizon without termination or truncation."
        )
    safe = events["success"]
    result = {
        "episodes": len(safe),
        "team_success_rate": mean_or_none(safe),
        "peer_collision_rate": mean_or_none(events["peer_contact"]),
        "static_collision_rate": mean_or_none(events["static_contact"]),
        "dynamic_collision_rate": mean_or_none(events["dynamic_contact"]),
        "disconnect_rate": mean_or_none(events["disconnected"]),
        "timeout_rate": mean_or_none(timeout),
        "successful_arrival_steps": mean_or_none(steps[safe]),
        "mean_episode_min_clearance": mean_or_none(min_clearance),
        "min_clearance_p05": min_clearance.quantile(0.05).item(),
        "mean_episode_min_connectivity_margin": mean_or_none(min_margin),
        "episode_success": safe.tolist(),
    }
    if (gap_width > 0).any():
        narrow = gap_width < 0.40
        result.update(
            single_file_episodes=int(narrow.sum()),
            single_file_success_rate=mean_or_none(safe[narrow]),
            wider_passage_success_rate=mean_or_none(safe[~narrow]),
        )
    return result


@torch.no_grad()
def evaluate(experiment, seed):
    if experiment.task.name.lower() != "swarm_navigation":
        raise ValueError("Expected a swarm_navigation checkpoint.")
    env = experiment.test_env
    scenario = env.scenario
    original_layout, original_gap_range = scenario.layout, scenario.gap_range
    results = {}
    try:
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            for index, layout in enumerate(LAYOUTS):
                scenario.set_layout(layout)
                results[layout] = layout_metrics(
                    env,
                    experiment.policy,
                    experiment.max_steps,
                    seed + 1009 * index,
                )
    finally:
        scenario.set_layout(original_layout, gap_range=original_gap_range)
    actor = experiment.model_config
    is_enn = isinstance(actor, EngramConfig)
    return {
        "actor": "enn" if is_enn else "gru",
        "alpha": actor.scale_factor if is_enn else None,
        "hidden_size": actor.hidden_size,
        "actor_parameters": sum(
            parameter.numel() for parameter in experiment.policy.parameters()
        ),
        "training_seed": experiment.seed,
        "layouts": results,
    }


def checkpoints(path):
    if path.is_file():
        return [path]
    candidates = sorted(
        path.glob("checkpoints/checkpoint_*.pt"),
        key=lambda file: int(file.stem.rsplit("_", 1)[1]),
    )
    if not candidates:
        raise ValueError(f"No checkpoints found in {path}.")
    return candidates


def score(result):
    return statistics.mean(
        row["team_success_rate"] for row in result["layouts"].values()
    )


def compare_run(label, path, args):
    candidates = checkpoints(path)
    validation = {
        path: inspect_checkpoint(
            path, args.validation_seed, args.validation_episodes, evaluator=evaluate
        )
        for path in candidates
    }
    if any(
        result["training_seed"] in (args.validation_seed, args.test_seed)
        for result in validation.values()
    ):
        raise ValueError("Training and evaluation seeds must be distinct.")
    selected = max(reversed(candidates), key=lambda item: score(validation[item]))
    final = candidates[-1]
    test = {
        path: inspect_checkpoint(
            path, args.test_seed, args.test_episodes, evaluator=evaluate
        )
        for path in dict.fromkeys((selected, final))
    }
    return {
        "label": label,
        "selected_checkpoint": str(selected),
        "final_checkpoint": str(final),
        "validation": {path.stem: result for path, result in validation.items()},
        "selected_test": test[selected],
        "final_test": test[final],
    }


def record_run_videos(report, output, args):
    videos = report["videos"] = {}
    for kind in ("selected", "final"):
        checkpoint = Path(report[f"{kind}_checkpoint"])
        if kind == "final" and checkpoint == Path(report["selected_checkpoint"]):
            videos[kind] = videos["selected"]
        else:
            videos[kind] = record_simulations(
                checkpoint,
                output / "videos" / report["label"] / kind,
                args,
                layouts=LAYOUTS,
                layout_kwargs={"gap_range": (0.30, 0.39)},
            )


def paired_differences(reports):
    paired = []
    for left, right in combinations(reports, 2):
        left_selected, right_selected = left["selected_test"], right["selected_test"]
        if left_selected["training_seed"] != right_selected["training_seed"]:
            continue
        if (left_selected["actor"], left_selected["alpha"]) == (
            right_selected["actor"],
            right_selected["alpha"],
        ):
            continue
        comparison = {
            "left": left["label"],
            "right": right["label"],
            "training_seed": left_selected["training_seed"],
        }
        for kind in ("selected_test", "final_test"):
            by_layout = {}
            for layout in LAYOUTS:
                first = left[kind]["layouts"][layout]["episode_success"]
                second = right[kind]["layouts"][layout]["episode_success"]
                differences = [
                    int(a) - int(b) for a, b in zip(first, second, strict=True)
                ]
                by_layout[layout] = {
                    "success_difference_pp": 100 * statistics.mean(differences),
                    "left_only_successes": differences.count(1),
                    "right_only_successes": differences.count(-1),
                }
            comparison[kind] = {
                "macro_success_difference_pp": statistics.mean(
                    case["success_difference_pp"] for case in by_layout.values()
                ),
                "layouts": by_layout,
            }
        paired.append(comparison)
    return paired


def train_suite(output, args):
    entry = Path(__file__).resolve().parent / "running/run_ippo_swarm_navigation.py"
    jobs = [(model, seed) for seed in args.seeds for model in MODELS]
    if any((output / f"{model}_s{seed}").exists() for model, seed in jobs):
        raise ValueError("Choose an output directory without existing runs.")
    env = os.environ | dict(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )

    def train(job):
        model, seed = job
        label = f"{model}_s{seed}"
        folder = output / label
        folder.mkdir()
        command = [
            sys.executable,
            str(entry),
            *MODELS[model],
            "--seed",
            str(seed),
            "--save-folder",
            str(folder),
            "--device",
            args.device,
            "--max-n-frames",
            str(args.frames),
            "--frames-per-batch",
            str(args.frames_per_batch),
            "--n-envs",
            str(args.n_envs),
            "--max-steps",
            str(args.max_steps),
            "--minibatch-size",
            str(args.minibatch_size),
            "--minibatch-iters",
            str(args.minibatch_iters),
            "--checkpoint-interval",
            str(args.checkpoint_interval),
            "--curriculum-frames",
            *(str(value) for value in args.curriculum_frames),
            "--exclude-buffer-from-checkpoint",
        ]
        (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        with (folder / "training.log").open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=env
            )
            print(f"Training {label} (pid {process.pid})", flush=True)
            if process.wait():
                return label, None
        result = next(folder.glob("*/results/results.json"), None)
        return label, result.parent.parent if result else None

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for future in as_completed([executor.submit(train, job) for job in jobs]):
            yield future.result()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", metavar="LABEL:PATH")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--frames", type=int, default=3_000_000)
    parser.add_argument("--frames-per-batch", type=int, default=6000)
    parser.add_argument("--n-envs", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--minibatch-size", type=int, default=3000)
    parser.add_argument("--minibatch-iters", type=int, default=15)
    parser.add_argument("--checkpoint-interval", type=int, default=600_000)
    parser.add_argument(
        "--curriculum-frames", type=int, nargs=2, default=(600_000, 1_200_000)
    )
    parser.add_argument("--validation-seed", type=int, default=20_261_209)
    parser.add_argument("--test-seed", type=int, default=20_361_209)
    parser.add_argument("--video-seed", type=int, default=20_461_209)
    parser.add_argument("--validation-episodes", type=int, default=128)
    parser.add_argument("--test-episodes", type=int, default=512)
    parser.add_argument("--videos-per-layout", type=int)
    parser.add_argument("--video-fps", type=int, default=10)
    args = parser.parse_args(argv)
    if args.videos_per_layout is None:
        args.videos_per_layout = 2 if args.train else 0
    if args.train == bool(args.runs):
        parser.error("Provide --train or one or more LABEL:PATH arguments.")
    labels = [item.partition(":") for item in args.runs]
    if any(
        not sep
        or not path
        or not label
        or Path(label).name != label
        or label in (".", "..")
        for label, sep, path in labels
    ):
        parser.error("Use LABEL:PATH with a single directory name as the label.")
    if len({label for label, _, _ in labels}) != len(labels):
        parser.error("Run labels must be unique.")
    if (
        min(args.jobs, args.validation_episodes, args.test_episodes, args.video_fps) < 1
        or args.videos_per_layout < 0
    ):
        parser.error(
            "Job, episode and FPS counts must be positive. Video count can be zero."
        )
    if (
        len(set(args.seeds)) != len(args.seeds)
        or args.validation_seed == args.test_seed
        or (set(args.seeds) & {args.validation_seed, args.test_seed})
    ):
        parser.error("Training, validation and test seeds must be distinct.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    if args.output is None:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="comparison_", dir=OUTPUT_ROOT))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    print(f"Output {output}", flush=True)
    runs = (
        train_suite(output, args)
        if args.train
        else (
            (label, Path(path).resolve())
            for label, path in (run.split(":", 1) for run in args.runs)
        )
    )
    reports, failures = [], {}
    for label, path in runs:
        if path is None:
            failures[label] = "Training failed. See training.log."
            continue
        try:
            report = compare_run(label, path, args)
            reports.append(report)
            if args.train:
                (path / "evaluation.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            if args.videos_per_layout:
                record_run_videos(report, output, args)
                if args.train:
                    (path / "evaluation.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
            print(f"{label}: {report['selected_checkpoint']}", flush=True)
        except Exception as error:
            failures[label] = f"{type(error).__name__}: {error}"
            print(f"{label}: {failures[label]}", file=sys.stderr, flush=True)
    reports.sort(key=lambda item: item["label"])
    summary = {
        "validation_seed": args.validation_seed,
        "test_seed": args.test_seed,
        "runs": reports,
        "paired_differences": paired_differences(reports),
        "failures": failures,
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(
            "Comparison finished with failures. See comparison.json and training logs."
        )


if __name__ == "__main__":
    main()
