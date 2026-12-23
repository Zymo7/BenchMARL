"""IPPO training on ``navigation_obs_avoidance`` with a selectable IPPO actor.

The actor is selected with ``--actor``:

* ``diff_han``  recurrent HAN with configurable obstacle observation; train ABC, or ABCD with --han-d-scale 1
* ``enn``  standard Engram Neural Network (``benchmarl.models.EngramConfig``)
* ``gru``  BenchMARL GRU, same hidden size and MLP head
* ``mlp``  feedforward BenchMARL MLP using ``--mlp-cells`` as hidden widths

``--alpha 0`` with ``--actor enn`` gives the no-Hebbian-trace ablation
(memory read uses the learned bank ``M`` only). The critic is always an MLP.
All other settings are shared between the variants, so runs differ only in
the actor.

Outputs go to ``examples/outputs/ENN_single_agent_navigation/runs/<experiment name>/``.

* ``<name>/<name>/scalars``   csv training curves
* ``<name>/checkpoints/``     periodic full experiment checkpoints
* ``<name>/results/``         final weights (``policy_state.pt``,
  ``critic_state.pt``) and ``results.json``
* ``<name>/videos/``          one ``eval_<i>.mp4`` per final evaluation episode

The CMA-ES HAN entry for this task is unchanged:
``examples/running/run_cmaes_han_navigation_obs_avoidance.py``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from benchmarl.models import DifferentiableHanConfig, EngramConfig, GruConfig, MlpConfig


DEFAULT_RUNS_DIR = (
    Path(__file__).resolve().parents[1] / "outputs/ENN_single_agent_navigation/runs"
)


LIDAR_REWARDS = dict(
    agent_collision_penalty=-0.1,
    obstacle_proximity_penalty=-0.01,
    obstacle_safety_distance=0.3,
    goal_bonus_mode="one_time",
    final_reward=1.0,
)
LEGACY_NAV_REWARDS = dict(
    agent_collision_penalty=-1.0,
    obstacle_proximity_penalty=0.0,
    obstacle_safety_distance=0.3,
    goal_bonus_mode="per_step",
    final_reward=0.01,
)


def resolve_navigation_defaults(args):
    if args.obs_mode is None:
        args.obs_mode = "lidar" if args.actor == "diff_han" else "nearest"
    rewards = LIDAR_REWARDS if args.obs_mode == "lidar" or args.actor == "diff_han" else LEGACY_NAV_REWARDS
    for key, value in rewards.items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def parse_args():
    return build_parser().parse_args()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Task
    p.add_argument("--n-static-obstacles", type=int, default=3)
    p.add_argument("--obstacle-radius", type=float, default=0.15)
    p.add_argument("--agent-radius", type=float, default=0.10)
    p.add_argument("--obstacle-sense-range", type=float, default=0.6)
    p.add_argument("--obs-mode", choices=["nearest", "nearest_k", "lidar"],
                   default=None,
                   help="'nearest': only the closest obstacle (9-dim obs, the "
                        "vector jumps when the closest one changes). "
                        "'nearest_k': the k closest obstacles in stable "
                        "distance order (6+3k dims, no jumps). "
                        "'lidar': 360-degree obstacle lidar (6+n_rays dims). HAN defaults to lidar.")
    p.add_argument("--n-lidar-rays", type=int, default=16,
                   help="Lidar rays in --obs-mode lidar. 16 never misses a "
                        "0.15-radius obstacle inside a 0.6 range.")
    p.add_argument("--lidar-range", type=float, default=None,
                   help="Lidar max range; defaults to --obstacle-sense-range.")
    p.add_argument("--slot-swap-margin", type=float, default=0.10,
                   help="Distance margin (world units) before two obstacles "
                        "swap slots in nearest_k mode.")
    p.add_argument("--nearest-k", type=int, default=3,
                   help="Number of obstacle slots in --obs-mode nearest_k.")
    p.add_argument("--agent-collision-penalty", type=float, default=None,
                   help="Reward per step while touching an obstacle. "
                        "-1.0 makes any exploration noise very expensive and "
                        "pushes the agent toward standing still; -0.05..-0.2 "
                        "trains much better.")
    p.add_argument("--obstacle-proximity-penalty", type=float, default=None,
                   help="Continuous penalty at contact, ramping linearly to 0 "
                        "at --obstacle-safety-distance surface clearance. "
                        "Gives a gradient before the agent actually hits. "
                        "0 disables. E.g. -0.05 with safety 0.3.")
    p.add_argument("--obstacle-safety-distance", type=float, default=None,
                   help="Surface clearance where the proximity penalty "
                        "reaches zero (only used when the proximity penalty "
                        "is non-zero).")
    p.add_argument("--goal-bonus-mode", choices=["one_time", "per_step"],
                   default=None,
                   help="'one_time' pays --final-reward exactly once on the "
                        "arrival step; 'per_step' pays it every step on the "
                        "goal (original behaviour).")
    p.add_argument("--final-reward", type=float, default=None,
                   help="Goal bonus. With --goal-bonus-mode one_time use a "
                        "large value (e.g. 1.0); with per_step keep it small.")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--legacy-time-limit", action="store_true",
                   help="Use VMAS's original combined termination flag for ablations.")
    add_model_and_training_args(p)
    return p


def add_model_and_training_args(p):
    # Actor
    p.add_argument("--actor", choices=["enn", "gru", "mlp", "diff_han"], default="enn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden-size", type=int, default=16)
    p.add_argument("--mlp-cells", type=int, nargs="*", default=[16, 16])
    p.add_argument("--han-base-mode", choices=["legacy", "static", "residual"], default="legacy",
                   help="Fixed random initial weights, trainable static weights, or trainable base with fast weights.")
    p.add_argument("--han-d-scale", type=float, choices=[0.0, 1.0], default=0.0)
    p.add_argument("--han-hidden-size", type=int, default=12)
    # ENN only
    p.add_argument("--memory-size", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.5,
                   help="ENN scale_factor in M + alpha*H; 0 = no-trace ablation.")
    p.add_argument("--hebbian-lr", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--sparsity-strength", type=float, default=0.1)
    p.add_argument("--trace-clip", type=float, default=0.1)
    p.add_argument("--hidden-smoothing", type=float, default=0.0,
                   help="EMA coefficient of the ENN's low-pass-filtered "
                        "recurrent hidden state. 0 = standard ENN; 0.3-0.7 "
                        "damps observation jitter like a GRU's gate.")

    # Critic
    p.add_argument("--critic-cells", type=int, nargs="*", default=[16, 16])

    # Training
    p.add_argument("--max-n-frames", type=int, default=3_000_000)
    p.add_argument("--frames-per-batch", type=int, default=6000)
    p.add_argument("--n-envs", type=int, default=30)
    p.add_argument("--minibatch-size", type=int, default=400)
    p.add_argument("--minibatch-iters", type=int, default=15,
                   help="PPO passes per batch. Use 5 for the lower-update comparison.")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--action-smoothness-coef", type=float, default=0.0,
                   help="Actor loss weight for squared changes in deterministic actions.")
    p.add_argument("--action-smoothness-warmup-frames", type=int, default=150_000)
    p.add_argument("--action-smoothness-ramp-frames", type=int, default=300_000)
    p.add_argument("--device", default="cpu",
                   help="Used for both sampling and training.")
    p.add_argument("--evaluation-interval", type=int, default=120_000)
    p.add_argument("--evaluation-episodes", type=int, default=10)
    p.add_argument("--no-evaluation", action="store_true")
    p.add_argument("--render", action="store_true",
                   help="Also record the first episode of every periodic "
                        "evaluation as a .pt tensor under the csv logger.")
    p.add_argument("--checkpoint-interval", type=int, default=300_000,
                   help="Frames between full checkpoints. 0 disables them.")
    p.add_argument("--no-final-videos", action="store_true",
                   help="Skip the final mp4 evaluation rollouts.")
    p.add_argument("--n-videos", type=int, default=10,
                   help="Number of final evaluation episodes to record.")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--from-checkpoint", default=None,
                   help="Skip training: load this checkpoint_<frames>.pt and "
                        "write results/ and videos/ into its experiment folder. "
                        "All model/task flags are taken from the checkpoint.")
    p.add_argument("--loggers", nargs="*", default=["csv"])
    p.add_argument("--save-folder", default=None,
                   help="Override the default experiment output directory.")


def make_actor_config(args):
    if args.actor == "diff_han":
        mode = args.obs_mode or "lidar"
        slots = min(args.nearest_k, args.n_static_obstacles)
        input_size = {"nearest": 9, "nearest_k": 6 + 3 * slots,
                      "lidar": 6 + args.n_lidar_rays}[mode]
        return DifferentiableHanConfig(
            hidden_size=args.han_hidden_size, d_scale=args.han_d_scale,
            input_size=input_size, base_mode=args.han_base_mode,
        )
    if args.actor == "mlp":
        return MlpConfig(
            num_cells=args.mlp_cells,
            layer_class=torch.nn.Linear,
            activation_class=torch.nn.Tanh,
        )
    mlp = dict(
        mlp_num_cells=args.mlp_cells,
        mlp_layer_class=torch.nn.Linear,
        mlp_activation_class=torch.nn.Tanh,
    )
    if args.actor == "enn":
        return EngramConfig(
            hidden_size=args.hidden_size,
            memory_size=args.memory_size,
            hebbian_lr=args.hebbian_lr,
            scale_factor=args.alpha,
            temperature=args.temperature,
            sparsity_strength=args.sparsity_strength,
            use_layer_norm=True,
            trace_clip=args.trace_clip,
            hebbian_noise_std=0.0,
            hidden_smoothing=args.hidden_smoothing,
            **mlp,
        )
    return GruConfig(
        hidden_size=args.hidden_size, n_layers=1, bias=True, dropout=0.0,
        compile=False, replay_hidden_state=getattr(args, "replay_gru_hidden", False),
        **mlp,
    )


def save_results(experiment, args):
    """Write the final weights and a summary, like HAN's han_results/."""
    results_dir = experiment.folder_name / "results"
    results_dir.mkdir(exist_ok=True)

    loss = experiment.losses["agents"]
    torch.save(loss.actor_network_params.state_dict(),
               results_dir / "policy_state.pt")
    torch.save(loss.critic_network_params.state_dict(),
               results_dir / "critic_state.pt")

    is_enn = isinstance(experiment.model_config, EngramConfig)
    if is_enn:
        actor = "enn"
    elif isinstance(experiment.model_config, DifferentiableHanConfig):
        actor = "diff_han"
    elif isinstance(experiment.model_config, MlpConfig):
        actor = "mlp"
    else:
        actor = "gru"
    summary = {
        "actor": actor,
        "actor_parameters": sum(p.numel() for p in experiment.policy.parameters()),
        "alpha": experiment.model_config.scale_factor if is_enn else None,
        "seed": experiment.seed,
        "source_checkpoint": args.from_checkpoint or getattr(args, "resume_checkpoint", None),
        "frames": experiment.total_frames,
        "iters": experiment.n_iters_performed,
        "last_collected_mean_return": experiment.mean_return,
        "task": dict(experiment.task.config),
        "minibatch_iters": experiment.config.on_policy_n_minibatch_iters,
        "action_smoothness_coef": experiment.algorithm_config.action_smoothness_coef,
        "action_smoothness_warmup_frames": experiment.algorithm_config.action_smoothness_warmup_frames,
        "action_smoothness_ramp_frames": experiment.algorithm_config.action_smoothness_ramp_frames,
        "actor_config": {
            k: v for k, v in vars(experiment.model_config).items()
            if not k.startswith("_")
        },
    }
    with open(results_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  weights saved to {results_dir}/")


def record_videos(experiment, n_episodes, fps):
    """Roll out the trained policy and write one mp4 per episode."""
    import torchvision

    video_dir = experiment.folder_name / "videos"
    video_dir.mkdir(exist_ok=True)
    env = experiment.test_env
    returns = []

    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for ep in range(n_episodes):
            frames = []

            def on_frame(e, _td, _frames=frames):
                frame = experiment.task.render_callback(experiment, e, _td)
                if frame is not None:
                    _frames.append(frame.copy())

            rollout = env.rollout(
                max_steps=experiment.max_steps,
                policy=experiment.policy,
                callback=on_frame,
                auto_cast_to_device=True,
                break_when_any_done=False,
            )
            # Reward lives under the agent group; the test env is vectorized
            # over evaluation_episodes, so average across that batch too.
            ep_return = rollout["next", "agents", "reward"].sum(dim=1).mean().item()
            returns.append(ep_return)

            if not frames:
                print(f"  ep{ep}: no frames rendered, return={ep_return:.2f}")
                continue
            vid = torch.tensor(np.stack(frames))  # (T, H, W, C)
            for dim in (1, 2):  # torchvision rejects odd frame sizes
                if vid.shape[dim] % 2 != 0:
                    vid = vid.narrow(dim, 1, vid.shape[dim] - 1)
            path = video_dir / f"eval_{ep}.mp4"
            torchvision.io.write_video(str(path), vid.numpy(), fps=fps)
            print(f"  ep{ep}: {len(frames)} frames, return={ep_return:.2f} -> {path.name}")

    print(f"  {n_episodes} videos in {video_dir}/, "
          f"mean return {sum(returns) / len(returns):.2f}")
    return returns


def export_from_checkpoint(args):
    """Rebuild the experiment from a checkpoint and export weights + videos."""
    ckpt = Path(args.from_checkpoint).resolve()
    experiment = Experiment.reload_from_file(
        str(ckpt),
        # Don't append to the original csv logs; no periodic evaluation.
        experiment_patch={"loggers": [], "evaluation": False,
                          "create_json": False, "render": False,
                          "save_folder": str(ckpt.parents[2])},
    )
    print(f"loaded {ckpt.name} ({experiment.total_frames} frames) "
          f"folder={experiment.folder_name}")
    save_results(experiment, args)
    if not args.no_final_videos:
        record_videos(experiment, args.n_videos, args.fps)
    experiment.close()


def main(args=None):
    if args is None:
        args = parse_args()
    if args.from_checkpoint is not None:
        export_from_checkpoint(args)
        return

    run_experiment(make_experiment(make_task(args), args), args)


def make_task(args):
    resolve_navigation_defaults(args)
    task = VmasTask.NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(
        n_static_obstacles=args.n_static_obstacles,
        obstacle_radius=args.obstacle_radius,
        agent_radius=args.agent_radius,
        obstacle_sense_range=args.obstacle_sense_range,
        obs_mode=args.obs_mode,
        nearest_k=args.nearest_k,
        slot_swap_margin=args.slot_swap_margin,
        n_lidar_rays=args.n_lidar_rays,
        lidar_range=args.lidar_range,
        agent_collision_penalty=args.agent_collision_penalty,
        obstacle_proximity_penalty=args.obstacle_proximity_penalty,
        obstacle_safety_distance=args.obstacle_safety_distance,
        goal_bonus_mode=args.goal_bonus_mode,
        final_reward=args.final_reward,
        max_steps=args.max_steps,
        separate_time_limit=not args.legacy_time_limit,
    )
    return task


def make_experiment(task, args, keep_all_checkpoints=False, *, callbacks=None):
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = args.device
    cfg.max_n_frames = args.max_n_frames
    cfg.on_policy_collected_frames_per_batch = args.frames_per_batch
    cfg.on_policy_n_envs_per_worker = args.n_envs
    cfg.on_policy_minibatch_size = args.minibatch_size
    cfg.on_policy_n_minibatch_iters = args.minibatch_iters
    cfg.lr = args.lr
    cfg.evaluation = not args.no_evaluation
    cfg.evaluation_static = True
    cfg.evaluation_interval = args.evaluation_interval
    cfg.evaluation_episodes = args.evaluation_episodes
    cfg.render = args.render
    cfg.checkpoint_interval = args.checkpoint_interval
    cfg.checkpoint_at_end = True
    if keep_all_checkpoints:
        cfg.keep_checkpoints_num = None
    if getattr(args, "exclude_buffer_from_checkpoint", False):
        cfg.exclude_buffer_from_checkpoint = True
    cfg.loggers = args.loggers
    save_folder = Path(args.save_folder) if args.save_folder else DEFAULT_RUNS_DIR
    save_folder.mkdir(parents=True, exist_ok=True)
    cfg.save_folder = str(save_folder.resolve())

    critic = MlpConfig(
        num_cells=args.critic_cells,
        layer_class=torch.nn.Linear,
        activation_class=torch.nn.Tanh,
    )
    algorithm = IppoConfig.get_from_yaml()
    algorithm.action_smoothness_coef = args.action_smoothness_coef
    algorithm.action_smoothness_warmup_frames = args.action_smoothness_warmup_frames
    algorithm.action_smoothness_ramp_frames = args.action_smoothness_ramp_frames
    return Experiment(
        task=task,
        algorithm_config=algorithm,
        model_config=make_actor_config(args),
        critic_model_config=critic,
        seed=args.seed,
        config=cfg,
        callbacks=callbacks,
    )


class HanEpochMetrics(Callback):
    """Record KL and clipping by PPO pass over the collected trajectories."""

    def on_train_end(self, training_td, group):
        passes = self.experiment.config.on_policy_n_minibatch_iters
        metrics = {}
        for key in ("kl_approx", "clip_fraction", "grad_norm_loss_objective"):
            values = training_td[key].reshape(passes, -1).mean(1)
            for epoch, value in enumerate(values, start=1):
                metrics[f"train/{group}/pass_{epoch}/{key}"] = value.item()
        self.experiment.logger.log(metrics, step=self.experiment.n_iters_performed)


def run_experiment(experiment, args):
    if isinstance(experiment.model_config, DifferentiableHanConfig):
        metrics = HanEpochMetrics()
        metrics.experiment = experiment
        experiment.callbacks.append(metrics)
    print(f"actor={args.actor} alpha={args.alpha if args.actor == 'enn' else '-'} "
          f"folder={experiment.folder_name}")
    try:
        experiment.run()
    except BaseException:
        ckpts = sorted(
            (experiment.folder_name / "checkpoints").glob("checkpoint_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if ckpts:
            print("\nTraining stopped early; results/ and videos/ were not "
                  "written. Export them from the latest checkpoint with:\n"
                  f"  python {Path(sys.argv[0]).name} --from-checkpoint {ckpts[-1]}\n")
        raise

    save_results(experiment, args)
    if not args.no_final_videos:
        record_videos(experiment, args.n_videos, args.fps)


if __name__ == "__main__":
    main()
