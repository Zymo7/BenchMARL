"""Compare navigation policies on matched, seeded first-episode rollouts.

Pass label:checkpoint or label:experiment-folder. With --validation-seed,
an experiment folder is evaluated on validation maps to select a checkpoint
before reporting its results on an independent set of test maps.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.experiment import Experiment


SINGLE_AGENT_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "outputs/ENN_single_agent_navigation"
)


def mean_or_none(values):
    return values.float().mean().item() if values.numel() else None


def p95_or_none(values):
    return values.quantile(0.95).item() if values.numel() else None


@torch.no_grad()
def evaluate(experiment, seed, exploration=ExplorationType.DETERMINISTIC):
    env = experiment.test_env
    scenario = env.scenario
    env.set_seed(seed)
    torch.manual_seed(seed)
    initial = env.reset()
    initial_obs = initial["agents", "observation"][:, 0]
    start = initial_obs[:, :2]
    goal_rel = initial_obs[:, 4:6]
    if scenario.obstacles:
        centers = torch.stack([obs.state.pos for obs in scenario.obstacles], dim=1)
        radii = scenario.agent_radius + scenario.obstacle_radius
        start_to_obstacle = centers - start[:, None]
        projection = (start_to_obstacle * goal_rel[:, None]).sum(dim=-1)
        projection = projection / goal_rel.square().sum(dim=-1, keepdim=True).clamp_min(
            1e-12
        )
        closest = (
            start_to_obstacle - projection.clamp(0, 1).unsqueeze(-1) * goal_rel[:, None]
        )
        blocked = (closest.norm(dim=-1) <= radii).any(dim=-1)
    else:
        blocked = torch.zeros(start.shape[0], dtype=torch.bool, device=start.device)

    with set_exploration_type(exploration):
        rollout = env.rollout(
            experiment.max_steps,
            policy=experiment.policy,
            auto_cast_to_device=True,
            break_when_any_done=False,
            auto_reset=False,
            tensordict=initial,
        )
    observation = rollout["next", "agents", "observation"][:, :, 0]
    done = rollout["next", "done"].squeeze(-1)
    valid = (done.long().cumsum(dim=1) - done.long()) == 0
    reached = (
        (observation[..., 4:6].norm(dim=-1) < scenario.goal.shape.radius) & valid
    ).any(dim=1)

    # Evaluate contact from signed circle clearance using the scenario's tolerance.
    # The initial centers belong to the first episode even after auto-resets.
    if scenario.obstacles:
        clearance = (observation[..., :2].unsqueeze(2) - centers.unsqueeze(1)).norm(
            dim=-1
        )
        clearance = clearance.amin(dim=-1) - radii
        contact = (clearance <= scenario.min_collision_distance) & valid
    else:
        clearance = None
        contact = torch.zeros_like(valid)
    collided = contact.any(dim=1)
    success = reached & ~collided
    jumps = rollout["agents", "action"][:, :, 0].diff(dim=1).norm(dim=-1)
    valid_pairs = valid[:, 1:]
    reward = rollout["next", "agents", "reward"][:, :, 0, 0]
    episode_steps = valid.sum(dim=1)
    return {
        "episodes": valid.shape[0],
        "blocked_episodes": blocked.sum().item(),
        "reach_rate": mean_or_none(reached),
        "collision_rate": mean_or_none(collided),
        "success_rate": mean_or_none(success),
        "timeout_rate": mean_or_none(~reached),
        "blocked_success_rate": mean_or_none(success[blocked]),
        "open_success_rate": mean_or_none(success[~blocked]),
        "steps_to_goal": mean_or_none(episode_steps[reached]),
        "success_steps": mean_or_none(episode_steps[success]),
        "action_jump_p95": p95_or_none(jumps[valid_pairs]),
        "success_action_jump_p95": p95_or_none(jumps[valid_pairs & success[:, None]]),
        "clearance_p05": (
            clearance.masked_fill(~valid, torch.inf).amin(dim=1).quantile(0.05).item()
            if clearance is not None
            else None
        ),
        "action_scale": rollout["agents", "scale"][:, :, 0][valid].mean().item(),
        "mean_return": (reward * valid).sum(dim=1).mean().item(),
    }


def inspect_checkpoint(checkpoint, seed, episodes, sampled=False, *, evaluator=evaluate):
    # Reloading writes config.pkl. Use a disposable output path to preserve the run.
    with tempfile.TemporaryDirectory(prefix="enn-eval-") as folder:
        experiment = Experiment.reload_from_file(
            str(checkpoint),
            experiment_patch={
                "save_folder": folder,
                "loggers": [],
                "evaluation": False,
                "create_json": False,
                "render": False,
                "evaluation_episodes": episodes,
                "sampling_device": "cpu",
                "train_device": "cpu",
                "buffer_device": "cpu",
                "restore_map_location": "cpu",
            },
        )
        try:
            experiment.policy.eval()
            metrics = evaluator(experiment, seed)
            if sampled:
                metrics["sampled"] = evaluator(experiment, seed, ExplorationType.RANDOM)
            return metrics
        finally:
            experiment.close()


def training_diagnostics(checkpoint):
    run = checkpoint.parent.parent
    # Output folders may have been renamed since the inner CSV directory was created.
    scalars = next(run.glob("*/scalars"), None)
    diagnostics = {}
    if scalars is not None:
        frames = int(checkpoint.stem.rsplit("_", 1)[-1])
        counter = scalars / "counters_total_frames.csv"
        last_iter = float("inf")
        if counter.exists():
            progress = np.loadtxt(counter, delimiter=",", ndmin=2)
            completed = progress[progress[:, 1] <= frames, 0]
            last_iter = completed[-1] if completed.size else -float("inf")
        for name in ("kl_approx", "clip_fraction", "entropy", "action_jump_sq"):
            path = scalars / f"train_agents_{name}.csv"
            if path.exists():
                points = np.loadtxt(path, delimiter=",", ndmin=2)
                values = points[points[:, 0] <= last_iter, 1]
                if values.size:
                    diagnostics[name] = float(values[-20:].mean())
    return diagnostics


def format_metric(value, fmt):
    return format(value, fmt) if value is not None else "n/a"


def select_checkpoint(path, seed, episodes):
    if path.is_file():
        return path, None
    checkpoints = sorted(
        path.glob("checkpoints/checkpoint_*.pt"),
        key=lambda candidate: int(candidate.stem.rsplit("_", 1)[-1]),
    )
    if not checkpoints:
        raise ValueError(f"No checkpoints in {path}")
    if seed is None:
        return checkpoints[-1], None

    def rank(metrics):
        jump = metrics["success_action_jump_p95"]
        return metrics["success_rate"], -jump if jump is not None else -float("inf")

    scores = {
        checkpoint: inspect_checkpoint(checkpoint, seed, episodes)
        for checkpoint in checkpoints
    }
    selected = max(
        reversed(checkpoints), key=lambda checkpoint: rank(scores[checkpoint])
    )
    return selected, scores[selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="*", help="label:checkpoint or label:experiment-folder"
    )
    parser.add_argument("--seed", type=int, default=20261207, help="Test map seed.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--validation-seed", type=int)
    parser.add_argument("--validation-episodes", type=int, default=128)
    parser.add_argument(
        "--only-latest", action="store_true", help="Select the latest checkpoint."
    )
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--json", type=Path, help="Save the metrics to this path.")
    args = parser.parse_args()
    if min(args.episodes, args.validation_episodes) < 1:
        parser.error("Episode counts must be positive.")
    if args.validation_seed == args.seed:
        parser.error("Validation and test seeds must differ.")
    if args.only_latest and args.validation_seed is not None:
        parser.error("Choose --only-latest or --validation-seed.")

    if args.runs:
        runs = [entry.split(":", 1) for entry in args.runs]
    else:
        runs = [
            (path.name, str(path))
            for path in sorted(
                SINGLE_AGENT_OUTPUT_DIR.rglob("ippo_navigation_obs_avoidance_*")
            )
            if any(path.glob("checkpoints/checkpoint_*.pt"))
        ]
    if not runs:
        parser.error("No runs with checkpoints found.")

    results = []
    for label, path in runs:
        checkpoint, validation = select_checkpoint(
            Path(path).resolve(), args.validation_seed, args.validation_episodes
        )
        metrics = inspect_checkpoint(checkpoint, args.seed, args.episodes, args.sampled)
        results.append(
            {
                "label": label,
                "checkpoint": str(checkpoint),
                "validation": validation,
                "test": metrics,
                "train_last_20": training_diagnostics(checkpoint),
            }
        )

    print(
        f"{'run':<29} {'reach':>7} {'contact':>7} {'safe':>7} {'blocked':>7} {'steps':>7} {'jump p95':>9} {'safe jump':>9}"
    )
    for result in results:
        print(f"{result['label']:<29}", end="")
        metrics = result["test"]
        for key in (
            "reach_rate",
            "collision_rate",
            "success_rate",
            "blocked_success_rate",
        ):
            print(f" {format_metric(metrics[key], '.1%'):>7}", end="")
        print(f" {format_metric(metrics['steps_to_goal'], '.1f'):>7}", end="")
        for key in ("action_jump_p95", "success_action_jump_p95"):
            print(f" {format_metric(metrics[key], '.3f'):>9}", end="")
        print()
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "test_seed": args.seed,
                    "validation_seed": args.validation_seed,
                    "runs": results,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
