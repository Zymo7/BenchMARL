"""Train the multi-agent comparison or evaluate existing navigation checkpoints."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.multi_navigation_obs_avoidance import (
    GOAL_COMPLETIONS,
    LAYOUTS,
    OBSERVATION_SIZES,
    SCENARIO_PRESETS,
    TaskConfig,
)
from benchmarl.models import EngramConfig
from compare_enn_factor_table import (
    inspect_checkpoint,
    mean_or_none,
    p95_or_none,
    training_diagnostics,
)


MODELS = {
    "enn_alpha05": ("--actor", "enn", "--alpha", "0.5"),
    "enn_alpha0": ("--actor", "enn", "--alpha", "0"),
    "gru": ("--actor", "gru"),
    "gru_matched": ("--actor", "gru", "--match-enn-parameters"),
}


def episode_metrics(rollout, goal_completion):
    done = rollout["next", "done"].squeeze(-1)
    valid = (done.long().cumsum(1) - done.long()) == 0
    agent_valid = valid.unsqueeze(-1)
    info = rollout["next", "agents", "info"]
    arrival = info["arrived"].squeeze(-1).bool() & agent_valid
    arrived = arrival.any(1)
    team_goal = (
        arrived.all(dim=1)
        if goal_completion == "individual"
        else (info["on_goal"].squeeze(-1).bool().all(-1) & valid).any(1)
    )
    peer_hit = (info["peer_contact"].squeeze(-1).bool() & agent_valid).any((1, 2))
    obstacle_hit = (info["obstacle_contact"].squeeze(-1).bool() & agent_valid).any(
        (1, 2)
    )
    safe = team_goal & ~peer_hit & ~obstacle_hit
    jumps = rollout["agents", "action"].diff(dim=1).norm(dim=-1)
    pairs = agent_valid[:, 1:].expand_as(jumps)
    steps = valid.sum(dim=1)
    first_arrivals = arrival.long().argmax(dim=1) + 1
    return {
        "episodes": valid.shape[0],
        "team_success_rate": mean_or_none(safe),
        "team_arrival_rate": mean_or_none(team_goal),
        "individual_arrival_rate": mean_or_none(arrived),
        "peer_collision_rate": mean_or_none(peer_hit),
        "obstacle_collision_rate": mean_or_none(obstacle_hit),
        "timeout_rate": mean_or_none(~team_goal),
        "last_arrival_steps": mean_or_none(
            first_arrivals.amax(dim=1)[arrived.all(dim=1)]
        ),
        "steps_to_team_goal": mean_or_none(steps[team_goal]),
        "successful_arrival_steps": mean_or_none(steps[safe]),
        "action_jump_p95": p95_or_none(jumps[pairs]),
        "success_action_jump_p95": p95_or_none(jumps[pairs & safe[:, None, None]]),
    }


@torch.no_grad()
def evaluate(experiment, seed, exploration=ExplorationType.DETERMINISTIC):
    if (
        experiment.task.name.lower()
        != VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.name.lower()
    ):
        raise ValueError("Expected a multi_navigation_obs_avoidance checkpoint.")
    env = experiment.test_env
    scenario = env.scenario
    previous_layout = scenario.layout
    results = {}
    try:
        for layout in LAYOUTS:
            scenario.set_layout(layout)
            env.set_seed(seed)
            torch.manual_seed(seed)
            with set_exploration_type(exploration):
                rollout = env.rollout(
                    experiment.max_steps,
                    policy=experiment.policy,
                    break_when_any_done=False,
                    auto_cast_to_device=True,
                )
            results[layout] = episode_metrics(rollout, scenario.goal_completion)
    finally:
        scenario.set_layout(previous_layout)
    model = experiment.model_config
    is_enn = isinstance(model, EngramConfig)
    return {
        "actor": "enn" if is_enn else "gru",
        "alpha": model.scale_factor if is_enn else None,
        "hidden_size": model.hidden_size,
        "n_agents": scenario.n_agents,
        "lidar_mode": scenario.lidar_mode,
        "scenario_preset": scenario.scenario_preset,
        "goal_completion": scenario.goal_completion,
        "actor_parameters": sum(p.numel() for p in experiment.policy.parameters()),
        "training_seed": experiment.seed,
        "layouts": results,
    }


def compare_run(label, path, args):
    if path.is_file():
        checkpoints = [path]
    else:
        checkpoints = sorted(
            path.glob("checkpoints/checkpoint_*.pt"),
            key=lambda file: int(file.stem.rsplit("_", 1)[-1]),
        )
    if not checkpoints:
        raise ValueError(f"No checkpoints found in {path}")
    if args.validation_checkpoint_interval:
        final_checkpoint = checkpoints[-1]
        checkpoints = [
            file
            for file in checkpoints
            if file == final_checkpoint
            or int(file.stem.rsplit("_", 1)[-1]) % args.validation_checkpoint_interval
            == 0
        ]

    def score(metrics):
        return statistics.mean(
            row["team_success_rate"] for row in metrics["layouts"].values()
        )

    validation = {
        checkpoint: inspect_checkpoint(
            checkpoint,
            args.validation_seed,
            args.validation_episodes,
            evaluator=evaluate,
        )
        for checkpoint in checkpoints
    }
    if any(
        metrics["training_seed"] in (args.validation_seed, args.test_seed)
        for metrics in validation.values()
    ):
        raise ValueError(
            f"{label} uses a training seed that overlaps an evaluation seed."
        )
    best = max(
        reversed(checkpoints), key=lambda checkpoint: score(validation[checkpoint])
    )
    final = checkpoints[-1]
    checkpoints_to_test = (best,) if best == final else (best, final)
    test = {
        checkpoint: inspect_checkpoint(
            checkpoint, args.test_seed, args.test_episodes, evaluator=evaluate
        )
        for checkpoint in checkpoints_to_test
    }
    return {
        "label": label,
        "selected_checkpoint": str(best),
        "final_checkpoint": str(final),
        "validation": {
            checkpoint.stem: metrics for checkpoint, metrics in validation.items()
        },
        "selected_test": test[best],
        "final_test": test[final],
        "selected_training_diagnostics": training_diagnostics(best),
        "final_training_diagnostics": training_diagnostics(final),
    }


def record_simulations(checkpoint, directory, args, *, layouts=LAYOUTS, layout_kwargs=None):
    import av

    @torch.no_grad()
    def render(experiment, seed):
        experiment.policy.eval()
        env = experiment.test_env
        scenario = env.scenario
        directory.mkdir(parents=True, exist_ok=True)
        videos = []
        for layout in layouts:
            scenario.set_layout(layout, **(layout_kwargs or {}))
            for index in range(args.videos_per_layout):
                env.set_seed(seed + index)
                torch.manual_seed(seed + index)
                initial = env.reset()
                target = directory / f"{layout}_{index}.mp4"
                temporary = target.with_suffix(".tmp.mp4")
                try:
                    with av.open(str(temporary), mode="w") as container:
                        container.metadata["title"] = (
                            f"Multi-agent navigation | {layout}"
                        )
                        stream = container.add_stream("libx264", rate=args.video_fps)
                        first = env.render(mode="rgb_array")
                        stream.width = first.shape[1] // 2 * 2
                        stream.height = first.shape[0] // 2 * 2
                        stream.pix_fmt = "yuv420p"
                        stream.options = {"threads": "1"}

                        def encode(image):
                            frame = av.VideoFrame.from_ndarray(
                                image[: stream.height, : stream.width], format="rgb24"
                            )
                            for packet in stream.encode(frame):
                                container.mux(packet)

                        def capture(current_env, _):
                            encode(current_env.render(mode="rgb_array"))

                        encode(first)
                        with set_exploration_type(ExplorationType.DETERMINISTIC):
                            env.rollout(
                                experiment.max_steps,
                                policy=experiment.policy,
                                callback=capture,
                                auto_cast_to_device=True,
                                break_when_any_done=True,
                                auto_reset=False,
                                tensordict=initial,
                            )
                        capture(env, None)
                        for packet in stream.encode():
                            container.mux(packet)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
                videos.append(str(target))
        return videos

    return inspect_checkpoint(checkpoint, args.video_seed, 1, evaluator=render)


def train_suite(output, args):
    entry = (
        Path(__file__).resolve().parent
        / "running/run_ippo_multi_navigation_obs_avoidance.py"
    )
    jobs = [(name, seed) for name in MODELS for seed in args.seeds]
    folders = {f"{model}_s{seed}": output / f"{model}_s{seed}" for model, seed in jobs}
    if any(folder.exists() for folder in folders.values()):
        raise ValueError("Choose an output directory without existing runs.")
    env = os.environ | dict(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )

    def train(job):
        model, seed = job
        label = f"{model}_s{seed}"
        folder = folders[label]
        folder.mkdir()
        command = [
            sys.executable,
            str(entry),
            *MODELS[model],
            "--seed",
            str(seed),
            "--n-agents",
            str(args.n_agents),
            "--device",
            args.device,
            "--save-folder",
            str(folder),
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
            "--layout",
            args.layout,
            "--lidar-mode",
            args.lidar_mode,
            "--scenario-preset",
            args.scenario_preset,
            "--goal-completion",
            args.goal_completion,
            "--first-contact-penalty",
            str(args.first_contact_penalty),
            "--obstacle-proximity-penalty",
            str(args.obstacle_proximity_penalty),
            "--no-evaluation",
        ]
        if args.exclude_buffer_from_checkpoint:
            command.append("--exclude-buffer-from-checkpoint")
        (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        with (folder / "training.log").open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=env
            )
            print(f"Training {label} (pid {process.pid})", flush=True)
            code = process.wait()
        if code:
            return label, None
        result_path = next(folder.glob("*/results/results.json"))
        return label, result_path.parent.parent

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(train, job) for job in jobs]
        for future in as_completed(futures):
            yield future.result()


def parse_args():
    defaults = TaskConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", metavar="LABEL:PATH")
    parser.add_argument(
        "--train", action="store_true", help="Train the four-model seeded suite."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory under examples/outputs/ENN_multi_agent_navigation by default.",
    )
    parser.add_argument("--validation-seed", type=int, default=20261206)
    parser.add_argument("--test-seed", type=int, default=20261207)
    parser.add_argument("--validation-episodes", type=int, default=128)
    parser.add_argument("--test-episodes", type=int, default=512)
    parser.add_argument(
        "--videos-per-layout",
        type=int,
        help="Number of MP4 clips per layout. Default is 2 with --train.",
    )
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--video-seed", type=int, default=20261208)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-agents", type=int, choices=(2, 4), default=4)
    parser.add_argument("--layout", choices=("mixed", *LAYOUTS), default="mixed")
    parser.add_argument(
        "--lidar-mode", choices=OBSERVATION_SIZES, default=defaults.lidar_mode
    )
    parser.add_argument(
        "--scenario-preset", choices=SCENARIO_PRESETS, default=defaults.scenario_preset
    )
    parser.add_argument(
        "--goal-completion", choices=GOAL_COMPLETIONS, default=defaults.goal_completion
    )
    parser.add_argument(
        "--first-contact-penalty", type=float, default=defaults.first_contact_penalty
    )
    parser.add_argument(
        "--obstacle-proximity-penalty",
        type=float,
        default=defaults.obstacle_proximity_penalty,
    )
    parser.add_argument("--frames", type=int, default=3_000_000)
    parser.add_argument("--frames-per-batch", type=int, default=6000)
    parser.add_argument("--n-envs", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--minibatch-size", type=int, default=3000)
    parser.add_argument("--minibatch-iters", type=int, default=15)
    parser.add_argument("--checkpoint-interval", type=int, default=600_000)
    parser.add_argument("--exclude-buffer-from-checkpoint", action="store_true")
    parser.add_argument(
        "--validation-checkpoint-interval",
        type=int,
        default=0,
        help="Validate checkpoints at this frame interval, plus the final one.",
    )
    args = parser.parse_args()
    if args.videos_per_layout is None:
        args.videos_per_layout = 2 if args.train else 0
    if args.train == bool(args.runs):
        parser.error("Provide --train or one or more LABEL:PATH arguments.")
    if any(":" not in run for run in args.runs):
        parser.error("Specify each run as LABEL:PATH.")
    if min(args.jobs, args.test_episodes, args.validation_episodes, args.video_fps) < 1:
        parser.error("Job and episode counts and video FPS must be positive.")
    if args.videos_per_layout < 0:
        parser.error("--videos-per-layout must be nonnegative.")
    if args.validation_checkpoint_interval < 0:
        parser.error("--validation-checkpoint-interval must be nonnegative.")
    if args.test_seed == args.validation_seed or not set(args.seeds).isdisjoint(
        (args.test_seed, args.validation_seed)
    ):
        parser.error("Training, validation and test seeds must be distinct.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be unique.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    if args.output is None:
        parent = Path(__file__).resolve().parent / "outputs/ENN_multi_agent_navigation"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(
            tempfile.mkdtemp(
                prefix="comparison_" if args.train else "evaluation_", dir=parent
            )
        )
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    print(f"Output {output}", flush=True)
    if args.train:
        runs = train_suite(output, args)
    else:
        runs = [
            (label, Path(path).resolve())
            for label, path in (run.split(":", 1) for run in args.runs)
        ]
    reports = []
    failures = []
    evaluation_failures = {}
    for index, (label, path) in enumerate(runs):
        if path is None:
            failures.append(label)
            continue
        try:
            report = compare_run(label, path, args)
            reports.append(report)
            if args.videos_per_layout:
                video_dir = (
                    path / "videos"
                    if args.train
                    else output / "videos" / f"run_{index + 1}"
                )
                final = Path(report["final_checkpoint"])
                selected = Path(report["selected_checkpoint"])
                final_clips = record_simulations(final, video_dir / "final", args)
                report["videos"] = {"final": final_clips}
                report["videos"]["selected"] = (
                    final_clips
                    if selected == final
                    else record_simulations(selected, video_dir / "selected", args)
                )
            if args.train:
                (path / "evaluation.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
        except Exception as error:
            evaluation_failures[label] = f"{type(error).__name__}: {error}"
            print(f"{label}: {evaluation_failures[label]}", file=sys.stderr, flush=True)
            continue
        print(label, report["selected_checkpoint"], flush=True)
    summary = {
        "validation_seed": args.validation_seed,
        "test_seed": args.test_seed,
        "runs": sorted(reports, key=lambda item: item["label"])
        if args.train
        else reports,
        "training_failures": sorted(failures),
        "evaluation_failures": evaluation_failures,
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures or evaluation_failures:
        raise SystemExit(
            "Comparison finished with failures. See comparison.json and training.log files."
        )


if __name__ == "__main__":
    main()
