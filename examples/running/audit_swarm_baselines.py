"""Replay the two zero-score seeds and positive controls on the original holdout."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from benchmarl.experiment import Experiment


@torch.no_grad()
def replay(checkpoint, reference, output):
    n = reference["n"]
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        exp = Experiment.reload_from_file(
            str(checkpoint), dict(save_folder=tmp, evaluation_episodes=n)
        )
        env = exp.test_env
        s = env.scenario
        env.set_seed(821349)
        torch.manual_seed(821349)
        td = env.reset()
        digest = hashlib.sha256(
            torch.stack([s.phase_offset, s.speed], 1).numpy().tobytes()
        ).hexdigest()
        if digest != reference["hash"]:
            raise RuntimeError("The historical map batch has changed")
        initial = s.goal_distance.clone()
        active = torch.ones(n, dtype=torch.bool)
        reached = torch.zeros_like(s.goal_reached)
        collision = torch.zeros_like(active)
        travel = torch.zeros_like(initial)
        previous = torch.stack([a.state.pos for a in s.world.agents], 1)
        for _ in range(200):
            action = exp.group_policies["agents"].get_dist(td).deterministic_sample
            if not torch.isfinite(action).all():
                raise ValueError("Nonfinite action")
            td["agents", "action"] = action
            step = env.step(td)
            pos = torch.stack([a.state.pos for a in s.world.agents], 1)
            travel += (pos - previous).norm(dim=-1) * active[:, None]
            previous = pos
            reached |= active[:, None] & s.goal_reached
            collision |= active & s.had_contact.any(1)
            active &= ~step["next", "done"].squeeze(-1)
            td = env.step_mdp(step)
        row = {key: reference[key] for key in ("tag", "seed", "frames", "n")}
        row.update(
            arrival=reached.float().mean().item(),
            collision=collision.float().mean().item(),
            safe=(reached.all(1) & ~collision).float().mean().item(),
            mean_path=travel.mean().item(),
            mean_progress=(initial - s.goal_distance).mean().item(),
            last_speed=torch.stack([a.state.vel.norm(dim=-1) for a in s.world.agents])
            .mean()
            .item(),
            last_action=action.norm(dim=-1).mean().item(),
        )
        row["matches"] = all(
            row[k] == reference[k] for k in ("arrival", "collision", "safe")
        )
        exp.close()
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = Path("examples/outputs/HAN研究/08_集群穿越/网络架构对照")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "baseline_audit.csv").open("x") as stream:
        for model, seed in [("mlp", 0), ("gru", 2), ("mlp", 1), ("gru", 1)]:
            for stage, frame in [("last", 3002368), ("first", 1572864)]:
                ref = json.loads(
                    (base / f"holdout/{model}-{seed}-{frame}.json").read_text()
                )
                path = next(
                    (base / stage / model / str(seed)).glob(
                        f"*/checkpoints/checkpoint_{frame}.pt"
                    )
                )
                row = replay(path, ref, args.output)
                if not stream.tell():
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
