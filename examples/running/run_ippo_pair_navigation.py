"""Matched CPU IPPO runs on the two-agent navigation tasks.

Reward variants are cumulative. R0 keeps the original task, R1 splits
proximity costs and sets first contact to -0.5, R2 shares progress and
rewards safe completion, R3 adds time cost and R4 penalizes mutual stalls.
R5 adds individual progress within 1.0 of the goal until first arrival.
Use a separate --output directory for each reward and training seed.
"""

import argparse
import time
from pathlib import Path

import torch

from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models import DifferentiableHanConfig, GruConfig, MlpConfig
from benchmarl.models.diff_han import DifferentiableHan


def make_experiment(
    name,
    layout,
    frames,
    seed,
    output,
    screen=False,
    reward="r0",
    retention=1.0,
    adaptive_retention=False,
    sequence_length=32,
    learning_rate=0.001,
    gate_jitter=False,
):
    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(n_agents=2, layout=layout, lidar_mode="peer", pair_reward=reward)
    if gate_jitter:
        task.config["gate_jitter"] = True
    if reward != "r0":
        task.config["first_contact_penalty"] = -0.5
    actor = MlpConfig.get_from_yaml()
    actor.num_cells = [32]
    if name == "gru":
        actor = GruConfig.get_from_yaml()
        actor.hidden_size = 9
        actor.mlp_num_cells = []
        actor.replay_hidden_state = True
    elif name == "han":
        actor = DifferentiableHanConfig(
            input_size=36,
            hidden_size=16,
            d_scale=1.0,
            base_mode="interaction",
            retention=retention,
            adaptive_retention=adaptive_retention,
        )
    cfg = ExperimentConfig.get_from_yaml()
    cfg.train_device = cfg.sampling_device = "cpu"
    cfg.on_policy_n_envs_per_worker = 4
    cfg.on_policy_collected_frames_per_batch = 128
    cfg.on_policy_minibatch_size = 64
    cfg.on_policy_n_minibatch_iters = 2
    if screen:
        if sequence_length not in (32, 64):
            raise ValueError("Expected 32 or 64 steps per trajectory")
        cfg.on_policy_n_envs_per_worker = 2048 // sequence_length
        cfg.on_policy_collected_frames_per_batch = 2048
        cfg.on_policy_minibatch_size = 512
        cfg.on_policy_n_minibatch_iters = 4
        cfg.lr = learning_rate
        cfg.checkpoint_interval = 65536
        cfg.keep_checkpoints_num = max(8, frames // 65536 + 2)
    cfg.max_n_frames = frames
    cfg.evaluation = cfg.create_json = False
    cfg.evaluation_episodes = 12
    cfg.loggers = []
    cfg.checkpoint_at_end = True
    output.mkdir(parents=True, exist_ok=True)
    cfg.save_folder = str(output.resolve())
    return Experiment(
        task=task,
        algorithm_config=IppoConfig.get_from_yaml(),
        model_config=actor,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=seed,
        config=cfg,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", "mlp", "gru", "han"], default="all")
    parser.add_argument(
        "--layout", choices=["open", "gate", "history", "blocked"], default="gate"
    )
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/pair_navigation"))
    parser.add_argument(
        "--screen",
        action="store_true",
        help="64 environments, 2048 frames per update, lr=0.001",
    )
    parser.add_argument(
        "--reward", choices=["r0", "r1", "r2", "r3", "r4", "r5"], default="r0"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Trusted matching checkpoint. --frames includes already collected frames.",
    )
    parser.add_argument(
        "--retention",
        type=float,
        default=1.0,
        help="Old fast-weight fraction retained per four-step HAN write",
    )
    parser.add_argument(
        "--adaptive-retention",
        action="store_true",
        help="Learn a scalar retention in [0.8,1] per agent and write",
    )
    args = parser.parse_args()
    if args.adaptive_retention and (args.model != "han" or args.retention != 1):
        parser.error("Adaptive retention requires --model han without --retention")
    if args.model != "han" and args.retention != 1:
        parser.error("Use --model han for retention training")
    if args.resume and args.model == "all":
        parser.error("Select the model matching the checkpoint")
    batch_size = 2048 if args.screen else 128
    if args.frames <= 0 or args.frames % batch_size:
        parser.error(f"frames must be a positive multiple of {batch_size}")
    for name in ["mlp", "gru", "han"] if args.model == "all" else [args.model]:
        exp = make_experiment(
            name,
            args.layout,
            args.frames,
            args.seed,
            args.output / args.layout / name,
            args.screen,
            args.reward,
            args.retention,
            args.adaptive_retention,
        )
        if args.resume:
            exp.load_state_dict(
                torch.load(args.resume, map_location="cpu", weights_only=False)
            )
            if (
                exp.total_frames >= args.frames
                or exp.n_iters_performed * batch_size != exp.total_frames
            ):
                exp.close()
                parser.error(
                    "Resume requires a larger total budget and the original batch size"
                )
            print("Resuming", args.resume, "from", exp.total_frames, "frames")
        policy = exp.losses["agents"].actor_network
        print(
            name,
            "parameters",
            sum(p.numel() for p in policy.parameters()),
            exp.folder_name,
        )
        grads = {}
        for module in policy.modules():
            if isinstance(module, DifferentiableHan):
                if module.retention_gate is not None:
                    module.retention_gate.weight.register_hook(
                        lambda g: grads.update(gate=g.norm().item())
                    )
                for key in "ABCD":
                    getattr(module.layers[0], key).register_hook(
                        lambda g, k=key: grads.update({k: g.norm().item()})
                    )
        start = time.monotonic()
        exp.run()
        print(
            name,
            "frames",
            exp.total_frames,
            "seconds",
            time.monotonic() - start,
            "last gradient norms",
            grads,
        )
