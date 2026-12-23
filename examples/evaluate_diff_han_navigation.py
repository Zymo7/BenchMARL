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
    CLEARANCE,
    CrossingScenario,
    Scenario,
    distance_to_segment,
)


GEOMETRY_KEYS = ("agent_radius", "obstacle_radius", "world_spawning_x", "world_spawning_y")


def layouts(count, seed, endpoint_clearance=CLEARANCE, task_config=None):
    if count < 1 or not 0 <= endpoint_clearance < float("inf"):
        raise ValueError("Expected positive layout count and finite, nonnegative clearance")
    task_config = task_config or {}
    sampler = vmas.make_env(
        Scenario(),
        num_envs=max(4096, 64 * count),
        device="cpu",
        seed=seed,
        n_static_obstacles=3,
        **{key: task_config[key] for key in GEOMETRY_KEYS if key in task_config},
    )
    sampler.reset(seed=seed)
    scene = sampler.scenario
    start = scene.world.agents[0].state.pos
    goal = scene.goal.state.pos
    obstacles = torch.stack([o.state.pos for o in scene.obstacles], dim=1)
    radius_sum = scene.agent_radius + scene.obstacle_radius
    route_clearance = radius_sum + max(0.01, scene.min_collision_distance)
    endpoint_distance = radius_sum + endpoint_clearance
    eligible = (
        ((obstacles - start[:, None]).norm(dim=-1).amin(1) >= endpoint_distance)
        & ((obstacles - goal[:, None]).norm(dim=-1).amin(1) >= endpoint_distance)
    )
    bounds = start.new_tensor([scene.world_spawning_x, scene.world_spawning_y])
    segment_distance = distance_to_segment(obstacles, start[:, None], goal[:, None]).amin(1)
    clear = segment_distance > route_clearance
    direction = torch.nn.functional.normalize(goal - start)
    lateral = torch.stack([-direction[:, 1], direction[:, 0]], dim=1)
    center = (goal + start) / 2
    feasible = torch.zeros_like(clear)
    for offset in (-0.65, 0.65):
        via = center + offset * lateral
        first = distance_to_segment(obstacles, start[:, None], via[:, None])
        second = distance_to_segment(obstacles, via[:, None], goal[:, None])
        feasible |= (torch.minimum(first, second).amin(1) > route_clearance) & (
            (via.abs() < bounds).all(dim=1)
        )
    blocked = segment_distance < radius_sum
    banks = {}
    for name, mask in (
        ("empty", torch.ones_like(clear)),
        ("random", torch.ones_like(clear)),
        ("direct", clear),
        ("detour", blocked & feasible),
    ):
        ids = (eligible & mask).nonzero().flatten()[:count]
        if len(ids) < count:
            raise ValueError(
                f"Found {len(ids)} of {count} {name} layouts with "
                f"{endpoint_clearance:g} endpoint clearance"
            )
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
    task_config = {
        key: value for key, value in exp.task.config.items()
        if key not in {"n_static_obstacles", "max_steps", "separate_time_limit"}
    }
    env = vmas.make_env(
        scene,
        num_envs=n,
        device="cpu",
        seed=seed,
        n_static_obstacles=data["obstacles"].shape[1],
        continuous_actions=True,
        clamp_actions=True,
        **task_config,
    )
    def policy_observation(obs):
        if scene.obs_mode != "nearest_k":
            return obs
        slots = (obs.shape[-1] - 6) // 3
        expected = min(scene.nearest_k, exp.task.config["n_static_obstacles"])
        vectors = obs[:, 6:6 + 2 * slots][:, :2 * expected]
        visible = obs[:, 6 + 2 * slots:][:, :expected]
        missing = max(0, expected - slots)
        return torch.cat((
            obs[:, :6],
            torch.nn.functional.pad(vectors, (0, 2 * missing)),
            torch.nn.functional.pad(visible, (0, missing)),
        ), dim=-1)

    obs = env.reset(seed=seed)[0]
    actor = next(
        (m for m in exp.policy.modules() if isinstance(m, DifferentiableHan)), None
    )
    base_mode = getattr(actor, "base_mode", "legacy")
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
            # Obstacle presence flags in nearest/nearest_k, returns in LiDAR.
            slots = (obs.shape[-1] - 6) // 3
            sensor = obs[:, 6:] if scene.obs_mode == "lidar" else obs[:, 6 + 2 * slots:]
            triggered |= active & (sensor > 0).any(dim=-1)
        td = TensorDict({}, [n])
        td["agents", "observation"] = policy_observation(obs)[:, None]
        td["is_init"] = torch.full((n, 1), t == 0)
        for key, value in state.items():
            td[key] = value
        td["agents", "han_freeze"] = triggered[:, None, None]
        exp.policy(td)
        if actor:
            due = (
                active & ~triggered & (state[actor.keys_by_name["phase"]][:, 0, 0] == 3)
            )
            if base_mode == "static":
                due.zero_()
            updates += int(due.sum())
            x = td["agents", "observation"]
            for i, layer in enumerate(actor.layers):
                key = actor.keys_by_name[f"weight{i}"]
                before = layer.initial if t == 0 and base_mode == "legacy" else state[key]
                effective = before if base_mode == "legacy" else layer.base + before
                after = td[("next", *key)]
                if due.any():
                    changes[i] += (after - before)[due].flatten(1).norm(dim=1).sum()
                    if layer.D is not None:
                        y = (x.unsqueeze(-2) @ effective).squeeze(-2)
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
                    x = ((x.unsqueeze(-2) @ effective).squeeze(-2)).tanh()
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
            contact = scene.agent_radius + scene.obstacle_radius + scene.min_collision_distance
            hit |= active & (near <= contact)
        duration += active
        reached |= obs[:, 4:6].norm(dim=1) < scene.goal.shape.radius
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


def evaluate(checkpoint, count=256, seed=20261211, endpoint_clearance=CLEARANCE):
    def run(exp, seed):
        banks = layouts(count, seed, endpoint_clearance, exp.task.config)
        result = {}
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            for name, data in banks.items():
                baseline, safe = episode(exp, data, "plastic", seed)
                result[name] = {"normal": baseline}
                if hasattr(exp.model_config, "base_mode"):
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
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--endpoint-clearance", type=float, default=CLEARANCE,
                        help="Minimum surface gap between either endpoint and each obstacle.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scores = evaluate(args.checkpoint, args.count, args.seed, args.endpoint_clearance)
    args.output.write_text(json.dumps(scores, indent=2))
