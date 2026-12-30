"""From-scratch, shared-policy IPPO with identical physical rewards on all maps."""

import argparse
import csv
import json
from pathlib import Path

import torch
from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.general_navigation import ALL_LAYOUTS, REWARD_OVERRIDES
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from benchmarl.models import DifferentiableHanConfig, MlpConfig
from benchmarl.models.diff_han import DifferentiableHan


class TrainingMetrics(Callback):
    def __init__(self, exp):
        self.experiment = exp
        self.net = next(
            (
                m
                for m in exp.group_policies["agents"].modules()
                if isinstance(m, DifferentiableHan)
            ),
            None,
        )

    @torch.no_grad()
    def on_batch_collected(self, batch):
        info = batch["next", "agents", "info"]
        done = batch["next", "done"].squeeze(-1)
        arrived = info["arrived"].squeeze(-1).bool()
        ids = info["layout_id"][:, :, 0, 0].long()
        enabled = info["enabled"].squeeze(-1).bool()
        batch.set(("agents", "course_active"), enabled)
        reached = arrived[done]
        self.row = dict(
            frames=self.experiment.total_frames,
            episodes=int(done.sum()),
            arrived=int((reached & enabled[done]).sum()),
            participants=int(enabled[done].sum()),
            complete=int(reached.all(-1).sum()),
            collision=int(info["had_contact"].squeeze(-1)[done].bool().any(-1).sum()),
            safe=int(
                (
                    reached.all(-1)
                    & ~info["had_contact"].squeeze(-1)[done].bool().any(-1)
                ).sum()
            ),
            mean_return=self.experiment.mean_return,
            reward=batch["next", "agents", "reward"].mean().item(),
        )
        if self.experiment.collector.env.scenario.layout == "swarm":
            self.row["swarm"] = int((ids == len(ALL_LAYOUTS)).sum())
        for i, name in enumerate(ALL_LAYOUTS):
            self.row[name] = int((ids == i).sum())
        if self.net is not None and self.net.retention_gate is not None:
            net = self.net
            h = batch[net.keys_by_name["weight0"]]
            self.row["fast_norm"] = h.flatten(-2).norm(dim=-1).mean().item()
            z = net.encoder(batch["agents", "observation"]).tanh()
            mask = (batch[net.keys_by_name["phase"]].squeeze(-1) == 3) & enabled
            previous = (
                batch[net.keys_by_name["previous"]][mask]
                if net.gate_context in ("change", "prediction", "weight_change")
                else None
            )
            gate = net.retention_value(z[mask], h[mask], previous)
            self.row.update(
                gate_mean=gate.mean().item(), gate_std=gate.std(unbiased=False).item()
            )

    def on_train_end(self, training_td, group):
        for k, v in training_td.items():
            if torch.is_tensor(v):
                self.row[k] = v.float().mean().item()
        exp = self.experiment
        scenario = exp.collector.env.scenario
        if scenario.layout == "mastery" and exp.total_frames % 131072 == 0:
            check_mastery(exp, scenario)
        path = self.experiment.folder_name / "metrics.csv"
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.row.keys())
            if f.tell() == 0:
                w.writeheader()
            w.writerow(self.row)


# Minimum arrival, maximum contact, minimum safe completion on current layouts.
MASTERY_LIMITS = (
    (0.9, 0.25, 0.65),
    (0.75, 0.40, 0.40),
    (0.72, 0.45, 0.35),
    (0.72, 0.45, 0.35),
)


@torch.no_grad()
def check_mastery(exp, sc):
    stage = sc.stage
    if stage >= 4:
        return
    env = exp.test_env
    s = env.scenario
    s.set_layout("mixed")
    s.set_evaluation_layouts(ALL_LAYOUTS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(395871)
        td = env.reset()
        live = torch.ones_like(s.tick, dtype=torch.bool)
        hit = torch.zeros_like(live)
        reached = ~s.enabled
        for _ in range(s.cfg.max_steps):
            td["agents", "action"] = (
                exp.group_policies["agents"].get_dist(td).deterministic_sample
            )
            step = env.step(td)
            hit |= live & s.had_contact.any(1)
            reached |= live[:, None] & s.goal_reached
            live &= ~step["next", "done"].squeeze(-1)
            if not live.any():
                break
            td = env.step_mdp(step)
        chosen = sc.weights[stage, s.layout_index] > 0
        arrival = (reached & s.enabled).sum(1) / s.enabled.sum(1)
        a, c, h = [
            float(x[chosen].float().mean())
            for x in (arrival, hit, reached.all(1) & ~hit)
        ]
    low, high, safe = MASTERY_LIMITS[stage]
    sc.streak = sc.streak + 1 if a >= low and c <= high and h >= safe else 0
    if sc.streak >= 2:
        sc.mastery_stage += 1
        sc.streak = 0
    with (exp.folder_name / "mastery.csv").open("a") as f:
        w = csv.writer(f)
        if not f.tell():
            w.writerow(
                [
                    "frames",
                    "stage",
                    "arrival",
                    "collision",
                    "safe",
                    "next_stage",
                    "streak",
                ]
            )
        w.writerow([exp.total_frames, stage, a, c, h, sc.stage, sc.streak])


def mask_inactive(module, args, losses):
    """Exclude parked agents from both IPPO objectives, including value loss."""
    active = args[0]["agents", "course_active"]
    for name, value in list(losses.items()):
        if name.startswith("loss_"):
            losses.set(name, value.reshape_as(active)[active].mean())
    return losses


def train(
    model,
    seed,
    output,
    frames,
    n_agents,
    lr,
    reward="G0",
    resume=None,
    stability=None,
    schedule=None,
    course=None,
    swarm_obs=None,
):
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    if resume is not None:
        previous = json.loads((resume.parents[2] / "settings.json").read_text())
        saved_obs = previous["task"].get("swarm_obs", "none")
        if swarm_obs is not None and swarm_obs != saved_obs:
            raise ValueError("Cannot change observation on resume")
        swarm_obs = saved_obs
        if course is None:
            course = previous["task"]["layout"]
        if course != previous["task"]["layout"]:
            raise ValueError("Cannot change course on resume")
    course = course or "mixed"
    if reward == "Swarm1" and course != "swarm":
        raise ValueError("Swarm1 requires --course swarm")
    swarm_obs = swarm_obs or "none"
    task.config.update(
        n_agents=n_agents,
        layout=course,
        swarm_obs=swarm_obs,
        **REWARD_OVERRIDES[reward],
    )
    actor = MlpConfig.get_from_yaml()
    matched = swarm_obs == "local"
    actor.num_cells = [31 if matched else 32]
    if model == "gru":
        from benchmarl.models.gru import GruConfig

        actor = GruConfig.get_from_yaml()
        actor.hidden_size = 8
        actor.mlp_num_cells = [15 if matched else 17]
    if model in ("han", "fixed", "H0", "H2", "H3", "F1", "F2", "F3", "F4", "F5", "F6"):
        actor = DifferentiableHanConfig(
            input_size={"none": 36, "center": 38, "global": 40, "local": 40}[swarm_obs],
            hidden_size=16,
            d_scale=1.0,
            base_mode="interaction",
            adaptive_retention=model in ("han", "F1", "F2", "F3", "F4", "F5", "F6"),
            gate_context={
                "F1": "weight",
                "F2": "change",
                "F3": "prediction",
                "F4": "channels",
                "F5": "auxiliary",
                "F6": "weight_change",
            }.get(model, "none"),
            retention={"fixed": 0.9, "H2": 0.95}.get(model, 1.0),
            disable_plasticity=model == "H0",
            static_width=37 if matched and model == "H0" else 0,
            global_retention=model == "H3",
        )
    cfg = ExperimentConfig.get_from_yaml()
    cfg.max_n_frames = frames
    cfg.lr = lr
    cfg.on_policy_n_envs_per_worker = 128
    cfg.on_policy_collected_frames_per_batch = 4096
    cfg.on_policy_minibatch_size = 512
    cfg.on_policy_n_minibatch_iters = 4
    cfg.checkpoint_interval = 131072
    cfg.keep_checkpoints_num = frames // 131072 + 2
    cfg.checkpoint_at_end = True
    cfg.evaluation = cfg.create_json = False
    cfg.loggers = []
    cfg.evaluation_episodes = 336 if course == "mastery" else 12
    root = output / model / str(seed)
    root.mkdir(parents=True, exist_ok=False)
    cfg.save_folder = str(root.resolve())
    if resume is not None:
        if stability is None:
            stability = previous.get("stability")
        if schedule is None:
            schedule = previous.get("schedule")
    schedule = schedule or "L0"
    if schedule != "L0" and (
        stability != "S5" or frames <= (1500000 if schedule == "L2" else 4096)
    ):
        raise ValueError("Decay requires S5 and a horizon beyond the decay start")
    algorithm = IppoConfig.get_from_yaml()
    algorithm.censor_tanh = stability in ("S5", "S6")
    exp = Experiment(
        task=task,
        algorithm_config=algorithm,
        model_config=actor,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=seed,
        config=cfg,
    )
    if resume is not None:
        if (
            previous["model"],
            previous["seed"],
            previous["reward"],
            previous["learning_rate"],
            previous["task"]["n_agents"],
        ) != (model, seed, reward, lr, n_agents):
            raise ValueError("Checkpoint does not match the requested training setting")
        exp.load_state_dict(torch.load(resume, map_location="cpu", weights_only=False))
        if exp.total_frames >= frames:
            raise ValueError("Target steps must exceed the restored steps")
        exp.collector.update_policy_weights_()
    params = sum(p.numel() for p in exp.group_policies["agents"].parameters())
    (root / "settings.json").write_text(
        json.dumps(
            dict(
                model=model,
                reward=reward,
                seed=seed,
                frames=frames,
                learning_rate=lr,
                parameters=params,
                task=task.config,
                initialization="random" if resume is None else str(resume),
                batch=4096,
                sequence=32,
                minibatch=512,
                epochs=4,
                stability=stability,
                schedule=schedule,
            ),
            indent=2,
        )
    )
    if course in ("uniform14", "curriculum", "mastery", "early_mix"):
        exp.collector.env.scenario.set_course_progress(exp.total_frames, frames)
        loss = exp.losses["agents"]
        loss.reduction = "none"
        loss.register_forward_hook(mask_inactive)
    if course == "mastery" and resume is not None:
        history = Path(resume).parents[1] / "mastery.csv"
        if exp.total_frames >= 131072:
            with history.open() as stream:
                last = [
                    row
                    for row in csv.DictReader(stream)
                    if int(row["frames"]) <= exp.total_frames
                ][-1]
            sc = exp.collector.env.scenario
            sc.mastery_stage, sc.streak = int(last["next_stage"]), int(last["streak"])
    exp._save_experiment()
    metrics = TrainingMetrics(exp)
    exp.callbacks.append(metrics)
    if model in ("F3", "F5"):

        def prediction_objective(module, args, losses):
            aux = metrics.net.prediction_loss
            losses.set("loss_objective", losses["loss_objective"] + aux)
            losses.set("prediction_mse", aux.detach())
            del metrics.net.prediction_loss
            return losses

        exp.losses["agents"].register_forward_hook(prediction_objective)
    if stability:
        from examples.running.general_stability import instrument

        with (root / "updates.csv").open("w", buffering=1) as stream:
            instrument(exp, stream, stability, lr, schedule)
            exp.run()
    else:
        exp.run()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model",
        choices=[
            "han",
            "mlp",
            "gru",
            "fixed",
            "H0",
            "H2",
            "H3",
            "F1",
            "F2",
            "F3",
            "F4",
            "F5",
            "F6",
        ],
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--agents", type=int, choices=[4, 8, 16], default=4)
    p.add_argument("--frames", type=int, default=524288)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--reward", choices=REWARD_OVERRIDES, default="G0")
    p.add_argument(
        "--resume",
        type=Path,
        help="Continue a matching run in a fresh output directory. Frames are cumulative.",
    )
    p.add_argument(
        "--stability",
        choices=["S0", "S1", "S2", "S3", "S4", "S5", "S6"],
        help="S0 original, S1 policy guard, S2 actor LR decay, S3 gradient guard, "
        "S4 all guards and decay, S5 endpoint probability fix, S6 S5 plus S4. "
        "Resuming inherits the saved mode unless overridden.",
    )
    p.add_argument(
        "--schedule",
        choices=["L0", "L1", "L2"],
        help="Actor LR: constant, linear from first batch, or linear after 1.5M frames",
    )
    p.add_argument(
        "--course",
        choices=["swarm", "mixed", "uniform14", "curriculum", "mastery", "early_mix"],
    )
    p.add_argument("--swarm-obs", choices=["none", "center", "global", "local"])
    a = p.parse_args()
    if a.frames <= 0 or a.frames % 4096:
        p.error("Frames must be a positive multiple of 4096")
    train(
        a.model,
        a.seed,
        a.output,
        a.frames,
        a.agents,
        a.lr,
        a.reward,
        a.resume,
        a.stability,
        a.schedule,
        a.course,
        a.swarm_obs,
    )
