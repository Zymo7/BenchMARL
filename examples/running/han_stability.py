"""Instrumented adaptive HAN/IPPO stability experiments (CPU)."""

import argparse
import csv
import math
import json
from pathlib import Path
import torch
from benchmarl.experiment.callback import Callback
from benchmarl.models.diff_han import DifferentiableHan
from examples.running.run_ippo_pair_navigation import make_experiment

SETTINGS = {
    "T0": (0.001, 32),
    "T1": (0.0003, 32),
    "T2_jitter": (0.001, 64),
    "warm_frozen_jitter_slow": (0.0003, 32),
    "warm_jitter_slow": (0.0003, 32),
    "T2": (0.001, 64),
    "T3": (0.0003, 64),
    "warm": (0.0003, 32),
    "slow": (0.0003, 32),
    "warm_slow": (0.0003, 32),
}


def count_safe_episodes(info, done, reset, hits=None):
    """Carry contact flags across collection boundaries until the next reset."""
    contact = (
        (info["peer_contact"].bool() | info["obstacle_contact"].bool())
        .flatten(2)
        .any(-1)
    )
    arrived = info["arrived"].bool().flatten(2).all(-1)
    if hits is None:
        hits = torch.zeros_like(done[:, 0])
    safe = 0
    for t in range(done.shape[1]):
        hits &= ~reset[:, t]
        hits |= contact[:, t]
        safe += int((done[:, t] & arrived[:, t] & ~hits).sum())
    n = int(done.sum())
    return safe, n, hits


class Monitor(Callback):
    def __init__(self, exp, writer=None):
        self.experiment = exp
        self.writer = writer
        self.net = next(
            m
            for m in exp.group_policies["agents"].modules()
            if isinstance(m, DifferentiableHan)
        )
        self.hits = None
        self.grads = {key: [] for key in "ABCD"}
        self.grads["gate"] = []
        for k in self.grads:
            p = (
                self.net.retention_gate.weight
                if k == "gate"
                else getattr(self.net.layers[0], k)
            )
            p.register_hook(
                lambda grad, key=k: self.grads[key].append(grad.norm().item())
            )

    @torch.no_grad()
    def on_batch_collected(self, batch):
        net = self.net
        a = batch["agents"]
        info = batch["next", "agents", "info"]
        safe, n, self.hits = count_safe_episodes(
            info,
            batch["next", "done"].squeeze(-1),
            batch["is_init"].squeeze(-1),
            self.hits,
        )
        h = batch[net.keys_by_name["weight0"]]
        z = net.encoder(a["observation"]).tanh()
        base = z @ net.layers[0].base
        fast = (z.unsqueeze(-2) @ h).squeeze(-2)
        correction = net.correction((base + fast).tanh() - base.tanh())
        mask = batch[net.keys_by_name["phase"]] == 3
        gate = 0.8 + 0.2 * net.retention_gate(z[mask.squeeze(-1)]).sigmoid()
        self.row = dict(
            frames=self.experiment.total_frames,
            episodes=n,
            safe=safe,
            success=safe / n if n else float("nan"),
            mean_return=self.experiment.mean_return,
            fast_norm=h.flatten(-2).norm(dim=-1).mean().item(),
            gate_mean=gate.mean().item(),
            gate_std=gate.std(unbiased=False).item(),
            correction=correction.norm(dim=-1).mean().item(),
            peer_contact=info["peer_contact"].float().mean().item(),
            wall_contact=info["obstacle_contact"].float().mean().item(),
        )

    def on_train_end(self, training_td, group):
        for k, v in training_td.items():
            if torch.is_tensor(v):
                self.row[k] = v.float().mean().item()
        for k, values in self.grads.items():
            self.row["grad_" + k] = sum(values) / len(values) if values else 0.0
            values.clear()
        file = self.experiment.folder_name / "metrics.csv"
        header = not file.exists()
        with file.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.row))
            if header:
                writer.writeheader()
            writer.writerow(self.row)
        if self.writer:
            for k, v in self.row.items():
                if math.isfinite(v):
                    self.writer.add_scalar(k, v, self.row["frames"])
            self.writer.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("setting", choices=SETTINGS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout", default="gate", choices=["gate", "history"])
    p.add_argument("--frames", type=int, default=501760)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--initialize-only", action="store_true")
    p.add_argument(
        "--select",
        action="store_true",
        help="Evaluate paired gate and blocked validation cases after training and save selected.json.",
    )
    p.add_argument(
        "--prior-output",
        type=Path,
        help="Include validation results before a continuation.",
    )
    args = p.parse_args()
    if args.select and (args.layout != "gate" or args.initialize_only):
        p.error("--select requires a gate training run")
    if args.prior_output and not (args.select and args.resume):
        p.error("--prior-output requires --select and --resume")
    if args.frames % 2048 or args.frames <= 0:
        p.error("Use a positive multiple of 2048 frames")
    if args.setting.startswith("warm") and not (args.teacher or args.resume):
        p.error("Warm initialization requires --teacher or --resume")
    if args.teacher and (args.resume or not args.setting.startswith("warm")):
        p.error("--teacher is only used for new warm runs")
    if args.initialize_only and not args.teacher:
        p.error("--initialize-only requires --teacher")
    lr, length = SETTINGS[args.setting]
    root = args.output / args.setting / str(args.seed) / args.layout
    exp = make_experiment(
        "han",
        args.layout,
        args.frames,
        args.seed,
        root,
        screen=True,
        reward="r4",
        adaptive_retention=True,
        sequence_length=length,
        learning_rate=lr,
        gate_jitter="jitter" in args.setting,
    )
    if args.resume:
        exp.load_state_dict(
            torch.load(args.resume, map_location="cpu", weights_only=False)
        )
    if args.setting.startswith("warm") and not args.resume:
        from examples.running.pretrain_pair_han import initialize

        net = next(
            m
            for m in exp.group_policies["agents"].modules()
            if isinstance(m, DifferentiableHan)
        )
        initialize(net, args.teacher, args.seed)
        exp.collector.update_policy_weights_()
        exp._save_experiment()
        if args.initialize_only:
            exp.close()
            raise SystemExit(0)
    if "frozen" in args.setting:
        actor = next(
            m
            for m in exp.group_policies["agents"].modules()
            if isinstance(m, DifferentiableHan)
        )
        for module in (actor.encoder, actor.action_head):
            module.requires_grad_(False)
    if args.setting.endswith("slow"):
        for param_group in exp.optimizers["agents"]["loss_objective"].param_groups:
            param_group["lr"] = 0.00003
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(exp.folder_name / "tb"))
    exp.callbacks.append(Monitor(exp, writer))
    try:
        exp.run()
    finally:
        if writer:
            writer.close()
    if args.select:
        from examples.running.validate_han_stability import assess
        from examples.running.select_han_stability import select

        milestones = {0, 196608, 393216, 501760, 655360, 983040, 1310720, args.frames}
        available = {
            int(f.stem.split("_")[-1])
            for f in exp.folder_name.glob("checkpoints/checkpoint_*.pt")
        }
        assess(root, 6141, 32, sorted(milestones & available), ["gate", "blocked"])
        roots = [args.output]
        if args.prior_output:
            roots.append(args.prior_output)
        choice = select(roots, args.setting, args.seed)
        (root / "selected.json").write_text(json.dumps(choice, indent=2))
        print("Selected", choice)
