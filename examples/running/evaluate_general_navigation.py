"""Deterministic matched-map evaluation. Count contacts only up to team termination."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from benchmarl.environments.vmas.general_navigation import (
    ALL_LAYOUTS,
    LAYOUTS,
    NEW_LAYOUTS,
)
from benchmarl.experiment import Experiment


@torch.no_grad()
def evaluate(checkpoint, output, seed, count, record=False, new=False):
    layouts = NEW_LAYOUTS if new else LAYOUTS
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        exp = Experiment.reload_from_file(
            str(checkpoint),
            dict(save_folder=tmp, evaluation_episodes=count * len(layouts)),
        )
        try:
            env = exp.test_env
            s = env.scenario
            s.set_layout("mixed")
            s.set_evaluation_layouts(layouts)
            env.set_seed(seed)
            torch.manual_seed(seed)
            td = env.reset()
            policy = exp.group_policies["agents"]

            def positions(entities):
                return torch.stack([e.state.pos for e in entities], 1).clone()

            initial = positions(s.world.agents)
            maps = dict(
                starts=initial,
                goals=positions(s.goals),
                obstacles=positions(s.obstacles),
                phase=s.phase_offset.clone(),
                speed=s.speed.clone(),
                rotation=s.rotation.clone(),
                mask_start=s.mask_start.clone(),
                mask_length=s.mask_length.clone(),
                layout=s.layout_index.clone(),
            )
            risk = []
            trace = [initial]
            moving = [s.blocker.state.pos.clone()]
            peer = torch.zeros_like(s.goal_reached)
            obstacle = peer.clone()
            steps = torch.zeros_like(s.tick)
            arrival = torch.zeros_like(s.goal_reached, dtype=torch.long)
            cumulative = torch.zeros_like(s.goal_distance)
            enabled = s.enabled.clone()
            active = torch.ones_like(s.tick, dtype=torch.bool)
            for t in range(s.cfg.max_steps):
                if record and s.cfg.risk_weighted_stall:
                    risk.append(td["agents", "observation"][..., 20:].amax(-1))
                td["agents", "action"] = policy.get_dist(td).deterministic_sample
                step = env.step(td)
                steps += active.long()
                peer |= active[:, None] & s.peer_contact
                obstacle |= active[:, None] & s.obstacle_contact
                arrival[(arrival == 0) & active[:, None] & enabled & s.goal_reached] = (
                    t + 1
                )
                cumulative += active[:, None] * s.step_reward
                active &= ~step["next", "done"].squeeze(-1)
                if record:
                    trace.append(positions(s.world.agents))
                    moving.append(s.blocker.state.pos.clone())
                if not active.any():
                    break
                td = env.step_mdp(step)
            complete = ((arrival > 0) | ~enabled).all(1)
            safe = complete & ~(peer | obstacle).any(1)
            results = {}
            for name in layouts:
                k = s.layout_index == ALL_LAYOUTS.index(name)
                assert int(k.sum()) == count
                results[name] = dict(
                    episodes=count,
                    agents=int(enabled[k][0].sum()),
                    collision=int((peer[k] | obstacle[k]).any(1).sum()),
                    arrived=int((arrival[k] > 0).sum()),
                    complete=int(complete[k].sum()),
                    safe=int(safe[k].sum()),
                    peer=int(peer[k].any(1).sum()),
                    obstacle=int(obstacle[k].any(1).sum()),
                    steps=float(steps[k].float().mean()),
                    mean_return=float(cumulative[k][enabled[k]].mean()),
                )
            tensors = dict(
                **maps,
                enabled=enabled,
                peer=peer,
                obstacle=obstacle,
                steps=steps,
                arrival=arrival,
                safe=safe,
                returns=cumulative,
            )
            if record:
                tensors.update(positions=torch.stack(trace), moving=torch.stack(moving))
            if risk:
                tensors["risk"] = torch.stack(risk)
            torch.save(tensors, output / "episodes.pt")
            report = dict(checkpoint=str(checkpoint), map_seed=seed, results=results)
            (output / "scores.json").write_text(json.dumps(report, indent=2))
            print(output, results, flush=True)
        finally:
            exp.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=87071)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--record", action="store_true")
    p.add_argument(
        "--new", action="store_true", help="Evaluate the eight additional layouts"
    )
    a = p.parse_args()
    if a.count < 1:
        p.error("Expected a positive map count")
    evaluate(a.checkpoint, a.output, a.seed, a.count, a.record, a.new)
