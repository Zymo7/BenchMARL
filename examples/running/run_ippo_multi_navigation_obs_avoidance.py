"""Train a shared ENN or GRU on local-observation multi-agent navigation."""

import argparse
from itertools import count, pairwise
from pathlib import Path

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.multi_navigation_obs_avoidance import (
    GOAL_COMPLETIONS,
    LAYOUTS,
    OBSERVATION_SIZES,
    SCENARIO_PRESETS,
    TaskConfig,
)
from benchmarl.experiment import Experiment
from run_ippo_enn_navigation_obs_avoidance import (
    add_model_and_training_args,
    export_from_checkpoint,
    make_experiment,
    run_experiment,
)


def matched_gru_size(reference_size, memory_size, mlp_cells, observation_size):
    """Match the parameter count of the ENN actor for the chosen observations."""

    def head_size(width):
        return sum(
            (left + 1) * right for left, right in pairwise((width, *mlp_cells, 4))
        )

    def gru_size(width):
        return 3 * width * (observation_size + width + 2) + head_size(width)

    d = reference_size
    # Encoder, integrator, output dense, two layer norms and the memory bank.
    target = (
        (observation_size + 1) * d
        + (3 * d + 1) * 4 * d
        + (4 + memory_size) * d
        + head_size(d)
    )
    upper = next(width for width in count(1) if gru_size(width) >= target)
    return min(
        (max(upper - 1, 1), upper), key=lambda width: abs(gru_size(width) - target)
    )


def parse_args():
    defaults = TaskConfig()
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument(
        "--match-enn-parameters",
        action="store_true",
        help="Choose a GRU width matching the ENN at --hidden-size.",
    )
    add_model_and_training_args(parser)
    parser.add_argument("--final-videos", dest="no_final_videos", action="store_false")
    parser.add_argument(
        "--exclude-buffer-from-checkpoint",
        action="store_true",
        help="Save model, optimizer and collector state without the last PPO batch.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="Continue training to the frame budget stored in a checkpoint.",
    )
    parser.set_defaults(
        hidden_size=32,
        mlp_cells=[32, 32],
        critic_cells=[64, 64],
        n_envs=120,
        minibatch_size=3000,
        lr=1e-4,
        evaluation_interval=150_000,
        evaluation_episodes=30,
        checkpoint_interval=600_000,
        no_final_videos=True,
        replay_gru_hidden=True,
        save_folder=str(
            Path(__file__).resolve().parents[1] / "outputs/ENN_multi_agent_navigation"
        ),
    )
    args = parser.parse_args()
    if args.from_checkpoint and args.resume_checkpoint:
        parser.error("Choose --resume-checkpoint or --from-checkpoint.")
    if (
        min(
            args.n_envs,
            args.frames_per_batch,
            args.max_steps,
            args.max_n_frames,
            args.hidden_size,
            args.memory_size,
            args.minibatch_size,
            args.minibatch_iters,
        )
        < 1
    ):
        parser.error("Environment, training and model sizes must be positive.")
    if args.match_enn_parameters:
        if args.actor != "gru":
            parser.error("--match-enn-parameters requires --actor gru")
        args.hidden_size = matched_gru_size(
            args.hidden_size,
            args.memory_size,
            args.mlp_cells,
            OBSERVATION_SIZES[args.lidar_mode],
        )
    if args.frames_per_batch % args.n_envs:
        parser.error("--frames-per-batch must be a multiple of --n-envs")
    if args.max_n_frames % args.frames_per_batch:
        parser.error("--max-n-frames must be a multiple of --frames-per-batch")
    if args.checkpoint_interval < 0 or args.checkpoint_interval % args.frames_per_batch:
        parser.error(
            "--checkpoint-interval must be a nonnegative multiple of --frames-per-batch"
        )
    return args


def main():
    args = parse_args()
    if args.from_checkpoint is not None:
        export_from_checkpoint(args)
        return
    if args.resume_checkpoint is not None:
        checkpoint = args.resume_checkpoint.resolve(strict=True)
        experiment = Experiment.reload_from_file(
            str(checkpoint),
            experiment_patch={
                "save_folder": str(checkpoint.parents[2]),
                "sampling_device": args.device,
                "train_device": args.device,
                "restore_map_location": args.device,
            },
        )
        run_experiment(experiment, args)
        return

    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(
        n_agents=args.n_agents,
        layout=args.layout,
        max_steps=args.max_steps,
        lidar_mode=args.lidar_mode,
        scenario_preset=args.scenario_preset,
        goal_completion=args.goal_completion,
        first_contact_penalty=args.first_contact_penalty,
        obstacle_proximity_penalty=args.obstacle_proximity_penalty,
    )
    if args.save_folder:
        Path(args.save_folder).mkdir(parents=True, exist_ok=True)
    experiment = make_experiment(task, args, keep_all_checkpoints=True)
    run_experiment(experiment, args)


if __name__ == "__main__":
    main()
