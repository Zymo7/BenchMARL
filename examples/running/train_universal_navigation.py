"""Shared-policy VMAS navigation. Use one fresh output directory per run."""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from benchmarl.algorithms import IppoConfig, MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models import MlpConfig
from benchmarl.models.navigation import (
    MODELS,
    STUDY_MODELS,
    NavigationConfig,
    NavigationControl,
    NavigationHan,
)
from benchmarl.models.navigation_memory import MIXED_TRIALS
from benchmarl.environments.vmas._universal_navigation import EVENTS
from examples.running.general_stability import instrument
from examples.running.run_general_navigation import TrainingMetrics, mask_inactive


class Metrics(TrainingMetrics):
    def __init__(self, exp, actor, budget):
        super().__init__(exp)
        self.actor = actor
        self.net = None  # The old logger assumes a fixed-size Swarm4 gate.
        self.budget = budget

    @torch.no_grad()
    def on_batch_collected(self, batch):
        super().on_batch_collected(batch)
        s = self.experiment.collector.env.scenario
        if self.budget is not None and self.row["episodes"]:
            rate = self.row["collision"] / self.row["episodes"]
            s.multiplier = max(
                0.0, min(10.0, s.multiplier + 0.5 * (rate - self.budget))
            )
        self.row["next_multiplier"] = s.multiplier
        net = self.actor
        if s.event_name == "study":
            info = batch["next", "agents", "info"]
            done = batch["next", "done"].squeeze(-1)
            events = info["assigned_event"][:, :, 0, 0][done]
            started = info["event_started"][:, :, 0, 0][done].bool()
            for name in ("normal", "wind", "gain", "blackout", "reverse"):
                assigned = events == EVENTS.index(name)
                self.row["assigned_" + name] = int(assigned.sum())
                self.row["started_" + name] = int((assigned & started).sum())
        if hasattr(net, "study") and net.study.banks:
            obs = batch["agents", "observation"]
            state = {k: batch[key] for k, key in net.keys_by_name.items()}
            trace = {}
            net.study(obs, state, batch["is_init"].unsqueeze(-2), trace=trace)
            active = obs[..., 2:4].norm(dim=-1) >= 0.1
            for key, value in trace.items():
                selected = value[active]
                if key in ("correction", "base"):
                    selected = selected.norm(dim=-1, keepdim=True)
                self.row["study_" + key] = (
                    selected.mean().item() if selected.numel() else 0.0
                )
                if key.startswith(("eta", "f", "r")):
                    for i, v in enumerate(selected.sum(0).tolist()):
                        self.row[f"sum_{key}_{i}"] = v
            self.row["study_active"] = int(active.sum())
        if isinstance(net, NavigationHan):
            weight = batch[net.keys_by_name["weight0"]]
            mask = (batch[net.keys_by_name["phase"]].squeeze(-1) == 3) & batch[
                "agents", "course_active"
            ]
            if net.write_each_step:
                mask = batch["agents", "course_active"]
            self.row["writes"] = int(mask.sum())
            self.row["fast_norm"] = weight[mask].flatten(-2).norm(dim=-1).mean().item()
            if net.gate_context == "feedback":
                obs = batch["agents", "observation"][mask]
                err = 10 * (
                    obs[:, :2]
                    - 0.75 * batch[net.keys_by_name["velocity"]][mask]
                    - 0.1 * obs[:, 4:6]
                )
                x = net.encoder(obs).tanh()
                features = torch.cat((x, weight[mask].norm(dim=-1), err), -1)
                write = 2 * net.write_gate(features).sigmoid()
                retain = net.retention_value(x, weight[mask], err)
                if net.write_each_step:
                    retain = retain.sqrt().sqrt()
                    write = write / ((1 + retain) * (1 + retain.square()))
                self.row.update(
                    write_mean=write.mean().item(),
                    write_std=write.std().item(),
                    retain_mean=retain.mean().item(),
                    retain_std=retain.std().item(),
                )


def train(args):
    torch.manual_seed(args.seed)
    model = NavigationConfig(
        args.model, args.rays, args.history, args.width, args.encoder
    )
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(
        universal=True,
        layout="mixed",
        n_agents=args.agents,
        mix_counts=args.mix_counts,
        rays=args.rays,
        history=args.history,
        first_contact_cost=1.5,
        risk_cost=args.risk_cost,
        hard_fraction=args.hard_fraction,
        disturbance="study"
        if args.model in MIXED_TRIALS
        else ("random" if args.perturb else "normal"),
    )
    if getattr(args, "three_step_cost", 0.0):
        task.config["three_step_cost"] = args.three_step_cost
    cfg = ExperimentConfig.get_from_yaml()
    cfg.max_n_frames = args.frames
    cfg.lr = 0.0007
    cfg.on_policy_n_envs_per_worker = 128
    cfg.on_policy_collected_frames_per_batch = 4096
    cfg.on_policy_minibatch_size = 512
    cfg.on_policy_n_minibatch_iters = 4
    cfg.evaluation = cfg.create_json = False
    cfg.evaluation_episodes = 12
    cfg.loggers = []
    cfg.checkpoint_interval = 131072
    cfg.keep_checkpoints_num = 3
    cfg.checkpoint_at_end = True
    cfg.exclude_buffer_from_checkpoint = True
    algorithm = (
        IppoConfig if args.algorithm == "ippo" else MappoConfig
    ).get_from_yaml()
    algorithm.censor_tanh = True
    algorithm.entropy_coef = 0.0
    if args.resume:
        previous = json.loads((args.resume.parents[2] / "settings.json").read_text())
        checks = dict(
            model=asdict(model),
            task=task.config,
            seed=args.seed,
            algorithm=args.algorithm,
            budget=args.budget,
            stability="S5",
        )
        for key, value in checks.items():
            if previous[key] != value:
                raise ValueError(f"Resume configuration differs in {key}")
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["state"]["total_frames"] >= args.frames:
            raise ValueError("Resume needs a larger cumulative frame count")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg.save_folder = str(root)
    exp = Experiment(
        task=task,
        algorithm_config=algorithm,
        model_config=model,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=args.seed,
        config=cfg,
    )
    if args.resume:
        exp.load_state_dict(saved)
        exp.collector.update_policy_weights_()
        if args.budget is not None:
            with (args.resume.parents[1] / "metrics.csv").open() as f:
                row = next(
                    r for r in csv.DictReader(f) if int(r["frames"]) == exp.total_frames
                )
            exp.collector.env.scenario.multiplier = float(row["next_multiplier"])
        (root / "resume.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(args.resume.resolve()),
                    initial_frames=exp.total_frames,
                ),
                indent=2,
            )
        )
    actor = next(
        m
        for m in exp.group_policies["agents"].modules()
        if isinstance(m, (NavigationHan, NavigationControl))
    )
    metadata = dict(
        model=asdict(model),
        task=task.config,
        seed=args.seed,
        frames=args.frames,
        algorithm=args.algorithm,
        stability="S5",
        budget=args.budget,
        parameters=sum(p.numel() for p in actor.parameters()),
        state_scalars=sum(math.prod(shape) for shape in actor.shapes.values()),
        scan_cache=args.rays * (args.history - 1),
    )
    (root / "settings.json").write_text(json.dumps(metadata, indent=2))
    exp.callbacks.append(Metrics(exp, actor, args.budget))
    loss = exp.losses["agents"]
    if args.mix_counts:
        loss.reduction = "none"
        loss.register_forward_hook(mask_inactive)
    if model.kind == "F3":

        def prediction_objective(module, inputs, losses):
            losses.set(
                "loss_objective", losses["loss_objective"] + actor.prediction_loss
            )
            del actor.prediction_loss
            return losses

        loss.register_forward_hook(prediction_objective)
    start = time.monotonic()
    with (root / "updates.csv").open("w") as stream:
        instrument(exp, stream, "S5", cfg.lr)
        exp.run()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise RuntimeError("Training produced non-finite weights")
    metadata["seconds"] = time.monotonic() - start
    (root / "settings.json").write_text(json.dumps(metadata, indent=2))
    torch.save(actor.state_dict(), root / "actor.pt")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=(*MODELS, *STUDY_MODELS))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--resume",
        type=Path,
        help="Trusted checkpoint from a matching run. Frames are cumulative.",
    )
    p.add_argument("--frames", type=int, default=3002368)
    p.add_argument("--algorithm", choices=("ippo", "mappo"), default="ippo")
    p.add_argument("--width", type=int)
    p.add_argument("--rays", type=int, choices=(16, 32, 64, 128), default=64)
    p.add_argument("--history", type=int, choices=(1, 3, 5))
    p.add_argument("--encoder", choices=("linear", "cnn"), default="cnn")
    p.add_argument("--agents", type=int, choices=(4, 8), default=4)
    p.add_argument("--mix-counts", action="store_true")
    p.add_argument("--perturb", action="store_true")
    p.add_argument("--risk-cost", type=float, default=0.0)
    p.add_argument(
        "--three-step-cost",
        type=float,
        default=0.0,
        help="Penalty for predicted close passes under the current action (three steps)",
    )
    p.add_argument("--hard-fraction", type=float, default=0.0)
    p.add_argument(
        "--budget",
        type=float,
        help="Target episode collision probability for dual updates",
    )
    a = p.parse_args()
    if a.model in ("long", "lstp"):
        a.encoder = "paper"
    if a.width is None:
        a.width = 256 if a.model in ("long", "lstp") else 16
    if a.history is None:
        a.history = {"long": 3, "lstp": 5}.get(a.model, 1)
    if (
        a.frames <= 0
        or a.frames % 4096
        or a.mix_counts
        and a.agents != 8
        or a.budget is not None
        and not 0 <= a.budget <= 1
    ):
        p.error(
            "Use positive multiples of 4096, 8 slots for mixed counts and a probability budget"
        )
    return a


if __name__ == "__main__":
    train(parse_args())
