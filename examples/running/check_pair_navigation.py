"""Run scripted feasibility checks and save per-step positions and contacts."""

import argparse
import json
from pathlib import Path

import torch
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.pair_metrics import score_pair


def make_pair(layout, count=1):
    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(layout=layout, n_agents=2, lidar_mode="peer")
    return task.get_env_fun(count, True, 0, "cpu")()


def scripted(layout, mode, path=None):
    env = make_pair(layout)
    try:
        td = env.reset()
        s = env.scenario
        priority = int(s.motion_sign.item() < 0) if layout == "history" else 0
        trace = []
        for t in range(200):
            pos = torch.stack([a.state.pos[0] for a in s.world.agents])
            vel = torch.stack([a.state.vel[0] for a in s.world.agents])
            target = torch.tensor([[1.3, 0.0], [-1.3, 0.0]])
            sign = 1 - 2 * priority
            if mode == "pass" and sign * pos[priority, 0] < 0.99:
                target[1 - priority] = torch.tensor([0.80 * sign, 0.36])
                if sign * pos[1 - priority, 0] < 0.55:
                    target[1 - priority, 1] = 0
                if abs(pos[1 - priority, 1]) < 0.29:
                    target[priority] = torch.tensor([-0.36 * sign, 0.0])
            if mode == "wall":
                target[:] = torch.tensor([0.0, 1.0])
            u = (10 * (target - pos) - 3 * vel).clamp(-1, 1)
            if mode == "stop" or (layout == "blocked" and t < 20):
                u.zero_()
            td["agents", "action"] = u[None]
            td = env.step(td)["next"]
            trace.append(
                (
                    torch.stack([a.state.pos[0] for a in s.world.agents]),
                    s.goal_reached[0].clone(),
                    s.peer_contact[0],
                    s.obstacle_contact[0],
                )
            )
            if td["done"].item():
                break
        data = [torch.stack(v) for v in zip(*trace)]
        result = score_pair(*data, priority=priority)
        if path is not None:
            record = dict(
                layout=layout, mode=mode, seed=0, priority=priority, metrics=result
            )
            record.update(
                zip(
                    ("positions", "arrived", "peer_contact", "obstacle_contact"),
                    [v.tolist() for v in data],
                )
            )
            path.write_text(json.dumps(record))
        return result
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/pair_scripts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for layout, mode in [
        ("open", "pass"),
        ("gate", "pass"),
        ("history", "pass"),
        ("blocked", "pass"),
        ("blocked", "stop"),
        ("gate", "rush"),
        ("gate", "wall"),
    ]:
        print(
            layout, mode, scripted(layout, mode, args.output / f"{layout}_{mode}.json")
        )
