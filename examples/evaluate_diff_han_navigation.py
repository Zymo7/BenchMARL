"""Paired first-episode evaluation of IPPO actors on fixed navigation layouts."""

import argparse
import json
from pathlib import Path

import torch
import vmas
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.models import DifferentiableHan
from compare_enn_factor_table import inspect_checkpoint
from compare_navigation_moving_obstacle import (
    CrossingScenario,
    Scenario,
    distance_to_segment,
)


def layouts(count, seed):
    sampler = vmas.make_env(
        Scenario(),
        num_envs=max(4096, 24 * count),
        device="cpu",
        seed=seed,
        n_static_obstacles=3,
    )
    sampler.reset(seed=seed)
    scene = sampler.scenario
    start = scene.world.agents[0].state.pos
    goal = scene.goal.state.pos
    obstacles = torch.stack([o.state.pos for o in scene.obstacles], dim=1)
    clear = distance_to_segment(obstacles, start[:, None], goal[:, None]).amin(1) > 0.26
    direction = torch.nn.functional.normalize(goal - start)
    lateral = torch.stack([-direction[:, 1], direction[:, 0]], dim=1)
    center = (goal + start) / 2
    feasible = torch.zeros_like(clear)
    for sign in (-1, 1):
        via = center + sign * 0.65 * lateral
        first = distance_to_segment(obstacles, start[:, None], via[:, None])
        second = distance_to_segment(obstacles, via[:, None], goal[:, None])
        feasible |= (torch.minimum(first, second).amin(1) > 0.26) & (
            via.abs().amax(1) < 1
        )
    blocked = (
        distance_to_segment(obstacles, start[:, None], goal[:, None]).amin(1) < 0.25
    )
    banks = {}
    for name, mask in (
        ("empty", torch.ones_like(clear)),
        ("random", torch.ones_like(clear)),
        ("direct", clear),
        ("detour", blocked & feasible),
    ):
        ids = mask.nonzero().flatten()[:count]
        if len(ids) < count:
            raise ValueError(f"Only {len(ids)} feasible layouts for {name}")
        centers = obstacles[ids, :0] if name == "empty" else obstacles[ids]
        banks[name] = dict(
            start=start[ids],
            goal=goal[ids],
            obstacles=centers,
            center=center[ids],
            lateral=lateral[ids],
            phase=torch.zeros(count),
        )
    return banks


@torch.no_grad()
def episode(exp, data, condition, seed):
    n = len(data["start"])
    scene = CrossingScenario(data, "absent")
    env = vmas.make_env(
        scene,
        num_envs=n,
        device="cpu",
        seed=seed,
        n_static_obstacles=data["obstacles"].shape[1],
        continuous_actions=True,
        clamp_actions=True,
    )
    obs = env.reset(seed=seed)[0]
    actor = next(
        (m for m in exp.policy.modules() if isinstance(m, DifferentiableHan)), None
    )
    state = {}
    if actor:
        state = {
            key: torch.zeros(n, 1, *actor.shapes[name])
            for name, key in actor.keys_by_name.items()
        }
    reached = torch.zeros(n, dtype=torch.bool)
    hit = torch.zeros_like(reached)
    triggered = torch.zeros_like(reached)
    duration = torch.zeros(n)
    changes = torch.zeros(2)
    updates = 0
    d_share_sum = torch.zeros(2)
    for t in range(exp.max_steps):
        active = ~reached
        if condition == "freeze40" and t == 40:
            triggered |= active
        if condition == "first_seen":
            triggered |= active & (obs[:, -1] > 0)
        td = TensorDict({}, [n])
        td["agents", "observation"] = obs[:, None]
        td["is_init"] = torch.full((n, 1), t == 0)
        for key, value in state.items():
            td[key] = value
        td["agents", "han_freeze"] = triggered[:, None, None]
        exp.policy(td)
        if actor:
            due = (
                active & ~triggered & (state[actor.keys_by_name["phase"]][:, 0, 0] == 3)
            )
            updates += int(due.sum())
            x = obs[:, None]
            for i, layer in enumerate(actor.layers):
                key = actor.keys_by_name[f"weight{i}"]
                before = layer.initial if t == 0 else state[key]
                after = td[("next", *key)]
                if due.any():
                    changes[i] += (after - before)[due].flatten(1).norm(dim=1).sum()
                    if layer.D is not None:
                        y = (x.unsqueeze(-2) @ before).squeeze(-2)
                        p, q = layer.activation_stat(x), layer.activation_stat(y)
                        terms = layer.activity_terms(
                            (
                                state[actor.keys_by_name[f"pairs{i}"]]
                                + p.unsqueeze(-1) * q.unsqueeze(-2)
                            )
                            / 4,
                            (state[actor.keys_by_name[f"pre{i}"]] + p) / 4,
                            (state[actor.keys_by_name[f"post{i}"]] + q) / 4,
                        )
                        drift = (layer.D * layer.d_scale).abs().mean()
                        total = (
                            sum(term[due].abs().flatten(1).mean(1) for term in terms)
                            + drift
                        )
                        d_share_sum[i] += (drift / total.clamp_min(1e-12)).sum()
                if i == 0:
                    x = ((x.unsqueeze(-2) @ before).squeeze(-2)).tanh()
                if triggered.any():
                    torch.testing.assert_close(
                        after[triggered],
                        before.expand_as(after)[triggered],
                        rtol=0,
                        atol=0,
                    )
            state = {key: td[("next", *key)] for key in state}
        obs = env.step([td["agents", "action"][:, 0]])[0][0]
        if data["obstacles"].shape[1]:
            near = (obs[:, None, :2] - data["obstacles"]).norm(dim=-1).amin(1)
            hit |= active & (near <= 0.250001)
        duration += active
        reached |= obs[:, 4:6].norm(dim=1) < 0.1
        if reached.all():
            break
    safe = reached & ~hit
    metrics = dict(
        n=n,
        safe_arrival=safe.float().mean().item(),
        collision=hit.float().mean().item(),
        timeout=(~reached).float().mean().item(),
        success_steps=duration[safe].mean().item() if safe.any() else None,
    )
    if actor:
        metrics.update(
            updates=updates,
            mean_layer_delta=(changes / max(updates, 1)).tolist(),
            mean_d_share=(d_share_sum / max(updates, 1)).tolist(),
        )
    if condition != "plastic":
        metrics.update(
            triggered=int(triggered.sum()),
            ended_before_trigger=int((~triggered & reached).sum()),
            timed_out_without_trigger=int((~triggered & ~reached).sum()),
        )
    return metrics, safe


def evaluate(checkpoint, count=256, seed=20261211):
    banks = layouts(count, seed)

    def run(exp, seed):
        result = {}
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            for name, data in banks.items():
                baseline, safe = episode(exp, data, "plastic", seed)
                result[name] = {"normal": baseline}
                if exp.model_config.is_rnn:
                    conditions = (
                        ["freeze40", "first_seen"] if name == "detour" else ["freeze40"]
                    )
                    for cond in conditions:
                        row, frozen = episode(exp, data, cond, seed)
                        row.update(
                            gained=int((frozen & ~safe).sum()),
                            lost=int((~frozen & safe).sum()),
                        )
                        result[name][cond] = row
        return result

    return inspect_checkpoint(Path(checkpoint), seed, count, evaluator=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(evaluate(args.checkpoint, args.count), indent=2))
