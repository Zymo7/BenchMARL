"""Train ENN or GRU on the shared-goal VMAS swarm navigation task."""

import argparse
from pathlib import Path

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas._swarm_curriculum import SwarmCurriculum
from benchmarl.environments.vmas.swarm_navigation import LAYOUTS, OBSERVATION_SIZE
from benchmarl.experiment import Experiment
from run_ippo_enn_navigation_obs_avoidance import (
    add_model_and_training_args,
    make_experiment,
    run_experiment,
    save_results,
)
from run_ippo_multi_navigation_obs_avoidance import matched_gru_size


TRAINING_DEFAULTS = {
    "hidden_size": 32,
    "memory_size": 16,
    "mlp_cells": [32, 32],
    "critic_cells": [64, 64],
    "n_envs": 120,
    "minibatch_size": 3000,
    "lr": 1e-4,
    "checkpoint_interval": 600_000,
    "no_evaluation": True,
    "no_final_videos": True,
    "replay_gru_hidden": True,
    "save_folder": str(
        Path(__file__).resolve().parents[1] / "outputs/ENN_swarm_navigation"
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_and_training_args(parser)
    parser.set_defaults(**TRAINING_DEFAULTS)
    parser.add_argument("--layout", choices=("mixed", *LAYOUTS), default="mixed")
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument(
        "--curriculum-frames", type=int, nargs=2, default=(600_000, 1_200_000)
    )
    parser.add_argument("--match-enn-parameters", action="store_true")
    parser.add_argument("--exclude-buffer-from-checkpoint", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.resume_checkpoint and args.from_checkpoint:
        parser.error("Choose either --resume-checkpoint or --from-checkpoint.")
    if args.resume_checkpoint or args.from_checkpoint:
        return args
    if (
        min(
            args.max_steps,
            args.n_envs,
            args.frames_per_batch,
            args.max_n_frames,
            args.minibatch_size,
            args.minibatch_iters,
            args.hidden_size,
            args.memory_size,
        )
        < 1
    ):
        parser.error("Environment, training and model sizes must be positive.")
    if args.frames_per_batch % args.n_envs or args.max_n_frames % args.frames_per_batch:
        parser.error(
            "Require complete environment batches and an integer number of batches."
        )
    if args.checkpoint_interval < 0 or args.checkpoint_interval % args.frames_per_batch:
        parser.error(
            "Checkpoint interval must be a nonnegative multiple of the batch size."
        )
    first, second = args.curriculum_frames
    if (
        not 0 < first < second
        or first % args.frames_per_batch
        or second % args.frames_per_batch
    ):
        parser.error(
            "Curriculum milestones must be increasing positive batch multiples."
        )
    if args.match_enn_parameters:
        if args.actor != "gru":
            parser.error("Parameter matching requires --actor gru.")
        args.hidden_size = matched_gru_size(
            args.hidden_size,
            args.memory_size,
            args.mlp_cells,
            OBSERVATION_SIZE,
        )
    return args


def main():
    args = parse_args()
    if args.resume_checkpoint or args.from_checkpoint:
        checkpoint = Path(args.resume_checkpoint or args.from_checkpoint).resolve(
            strict=True
        )
        experiment = Experiment.reload_from_file(
            str(checkpoint),
            experiment_patch={
                "save_folder": str(checkpoint.parents[2]),
                "sampling_device": args.device,
                "train_device": args.device,
                "restore_map_location": args.device,
            },
        )
        if experiment.task.name.lower() != "swarm_navigation":
            experiment.close()
            raise ValueError("Expected a swarm_navigation checkpoint.")
        if args.resume_checkpoint:
            run_experiment(experiment, args)
        else:
            try:
                save_results(experiment, args)
            finally:
                experiment.close()
        return

    task = VmasTask.SWARM_NAVIGATION.get_from_yaml()
    task.config.update(layout=args.layout, max_steps=args.max_steps)
    experiment = make_experiment(
        task,
        args,
        keep_all_checkpoints=True,
        callbacks=[SwarmCurriculum(args.curriculum_frames)],
    )
    run_experiment(experiment, args)


if __name__ == "__main__":
    main()
