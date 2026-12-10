"""Compare frozen single-agent policies with extra static or moving obstacles.

Usage:
    python examples/compare_navigation_moving_obstacle.py CHECKPOINT_REPORT [OUTPUT_DIR]

The report supplies rows of seeds and checkpoints as produced by the 3M-frame
ENN evaluation. Use --second-obstacle-from MAPS_JSON to compare one and two
moving obstacles starting from layouts saved by the one-obstacle evaluation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
from statistics import mean, stdev
import subprocess
import sys
import tempfile

import torch
import vmas
from torchrl.envs import StepCounter, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.experiment import Experiment
from benchmarl.utils import _add_rnn_transforms

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO / "examples/outputs/ENN_single_agent_navigation"
Scenario = runpy.run_path(str(REPO / "vmas/scenarios/navigation_obs_avoidance.py"))[
    "Scenario"
]
SEED = 20261210
CLEARANCE = 0.30
RADIUS = 0.15
AGENT_RADIUS = 0.10
AMPLITUDE = 0.32
PERIOD = 6.4
MODES = ("absent", "stationary", "moving")
TWO_OBSTACLE_MODES = ("moving", "moving_two")
MOVING_PAIR_GAP = 0.05
SECOND_OBSTACLE_SEED = SEED + 1
BASELINE_MODELS = ("enn_alpha05", "enn_alpha0", "gru")


def distance_to_segment(points, a, b):
    direction = b - a
    delta = points - a
    t = (delta * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-12)
    return (delta - t.clamp(0, 1).unsqueeze(-1) * direction).norm(dim=-1)


class CrossingScenario(Scenario):
    """Extend the original 2D LiDAR scenario with kinematic obstacles."""

    def __init__(self, data, mode):
        super().__init__()
        self.scene_data = data
        self.mode = mode

    def make_world(self, batch_dim, device, **kwargs):
        static_count = kwargs.pop("n_static_obstacles")
        (
            self.start,
            self.goal_position,
            self.static_centers,
            self.center,
            self.lateral,
            self.phase,
        ) = (
            self.scene_data[key].to(device)
            for key in ("start", "goal", "obstacles", "center", "lateral", "phase")
        )
        assert (
            len(self.start) == batch_dim
            and self.static_centers.shape[1] == static_count
        )
        self.motion_step = torch.zeros(batch_dim, device=device, dtype=torch.long)
        two_moving = self.mode == "moving_two"
        if two_moving:
            self.second_center = self.scene_data["second_center"].to(device)
            self.second_phase = self.scene_data["second_phase"].to(device)
        world = super().make_world(
            batch_dim,
            device,
            n_static_obstacles=static_count + (self.mode != "absent") + two_moving,
            **kwargs,
        )
        self.crossing = self.obstacles[static_count] if self.mode != "absent" else None
        self.second_crossing = self.obstacles[-1] if two_moving else None
        world.agents[0].goal_dist = world.agents[0].state.pos.new_zeros(batch_dim)
        return world

    def motion_position(self, step):
        angle = self.phase + (2 * torch.pi / PERIOD) * self.world.dt * step
        return self.center + AMPLITUDE * torch.sin(angle).unsqueeze(-1) * self.lateral

    def second_motion_position(self, step):
        angle = self.second_phase + (2 * torch.pi / PERIOD) * self.world.dt * step
        return (
            self.second_center
            + AMPLITUDE * torch.sin(angle).unsqueeze(-1) * self.lateral
        )

    def reset_world_at(self, env_index=None):
        rows = slice(None) if env_index is None else env_index
        agent = self.world.agents[0]
        agent.set_pos(self.start[rows].clone(), batch_index=env_index)
        self.goal.set_pos(self.goal_position[rows].clone(), batch_index=env_index)
        for i, obstacle in enumerate(self.obstacles[: self.static_centers.shape[1]]):
            obstacle.set_pos(
                self.static_centers[rows, i].clone(), batch_index=env_index
            )
        if self.crossing is not None:
            self.crossing.set_pos(self.motion_position(0)[rows], batch_index=env_index)
        if self.second_crossing is not None:
            self.second_crossing.set_pos(
                self.second_motion_position(0)[rows], batch_index=env_index
            )
        self.motion_step[rows] = 0
        self.on_goal[rows] = False
        self.goal_reached[rows] = False
        agent.goal_dist[rows] = (self.goal_position[rows] - self.start[rows]).norm(
            dim=-1
        )

    def pre_step(self):
        self.motion_step.add_(1)
        if self.mode in TWO_OBSTACLE_MODES:
            self.crossing.set_pos(
                self.motion_position(self.motion_step), batch_index=None
            )
        if self.second_crossing is not None:
            self.second_crossing.set_pos(
                self.second_motion_position(self.motion_step), batch_index=None
            )

    def info(self, agent):
        info = super().info(agent)
        if self.crossing is not None:
            info["crossing_obstacle_pos"] = self.crossing.state.pos.clone()
        if self.second_crossing is not None:
            info["second_crossing_obstacle_pos"] = (
                self.second_crossing.state.pos.clone()
            )
        return info


def build_maps(count):
    sampler = vmas.make_env(
        scenario=Scenario(),
        num_envs=8192,
        device="cpu",
        seed=SEED,
        n_static_obstacles=3,
        agent_radius=AGENT_RADIUS,
        obstacle_radius=RADIUS,
    )
    sampler.reset()
    scene = sampler.scenario
    start = scene.world.agents[0].state.pos
    goal = scene.goal.state.pos
    obstacles = torch.stack([o.state.pos for o in scene.obstacles], dim=1)
    path = goal - start
    direction = path / path.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    lateral = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
    center = (start + goal) / 2
    a, b = center - AMPLITUDE * lateral, center + AMPLITUDE * lateral
    radius_sum = RADIUS + AGENT_RADIUS
    # Filter whole motion segments, not merely the obstacle's first position.
    eligible = (
        (
            (obstacles - start[:, None]).norm(dim=-1).amin(dim=1)
            >= radius_sum + CLEARANCE
        )
        & (
            (obstacles - goal[:, None]).norm(dim=-1).amin(dim=1)
            >= radius_sum + CLEARANCE
        )
        & (distance_to_segment(start, a, b) >= radius_sum + CLEARANCE)
        & (distance_to_segment(goal, a, b) >= radius_sum + CLEARANCE)
        & (
            distance_to_segment(obstacles, a[:, None], b[:, None]).amin(dim=1)
            >= 2 * RADIUS + 0.05
        )
        & (
            distance_to_segment(obstacles, start[:, None], goal[:, None]).amin(dim=1)
            > radius_sum + 0.03
        )
        & (torch.stack((a, b)).abs().amax(dim=(0, 2)) <= 1)
    )
    ids = eligible.nonzero().flatten()[:count]
    if len(ids) != count:
        raise ValueError(f"Found {len(ids)} eligible maps for a requested {count}")
    rng = torch.Generator().manual_seed(SEED)
    data = {
        key: values[ids]
        for key, values in zip(
            ("start", "goal", "obstacles", "center", "lateral"),
            (start, goal, obstacles, center, lateral),
        )
    }
    data["phase"] = torch.rand(count, generator=rng) * (2 * torch.pi)
    return {key: value.tolist() for key, value in data.items()}, int(eligible.sum())


def add_second_obstacle(source):
    """Keep prior layouts that admit a second nearby, collision-free track."""
    data = {key: torch.tensor(values) for key, values in source["positions"].items()}
    start, goal = data["start"], data["goal"]
    direction = torch.nn.functional.normalize(goal - start, dim=-1)
    lateral = data["lateral"]
    offsets = torch.cartesian_prod(torch.arange(-20, 21), torch.arange(-24, 25)) * 0.025
    along, across = offsets.unbind(dim=-1)
    centers = (
        data["center"][:, None]
        + along[None, :, None] * direction[:, None]
        + across[None, :, None] * lateral[:, None]
    )
    a = centers - AMPLITUDE * lateral[:, None]
    b = centers + AMPLITUDE * lateral[:, None]
    endpoint_minimum = RADIUS + AGENT_RADIUS + CLEARANCE
    obstacle_minimum = 2 * RADIUS + MOVING_PAIR_GAP
    eligible = (
        (torch.maximum(a.abs(), b.abs()).amax(dim=-1) <= 1)
        & (distance_to_segment(start[:, None], a, b) >= endpoint_minimum)
        & (distance_to_segment(goal[:, None], a, b) >= endpoint_minimum)
        & (
            distance_to_segment(
                data["obstacles"][:, None], a[:, :, None], b[:, :, None]
            ).amin(dim=-1)
            >= obstacle_minimum
        )
        & (across.abs() - AMPLITUDE <= RADIUS + AGENT_RADIUS)
    )

    shifts = torch.tensor([-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    # With parallel equal-frequency tracks, the relative sinusoid's amplitude
    # is 2 A |sin(shift/2)|. This bound covers all times between VMAS steps too.
    relative_amplitude = 2 * AMPLITUDE * (shifts / 2).sin().abs()
    closest_across = (across[:, None].abs() - relative_amplitude).clamp_min(0)
    separation = torch.hypot(along[:, None], closest_across)
    eligible = eligible[:, :, None] & (separation >= obstacle_minimum)
    rng = torch.Generator().manual_seed(SECOND_OBSTACLE_SEED)
    rows, second_centers, second_phases = [], [], []
    for row, allowed in enumerate(eligible):
        # Vary phase between obstacles whenever the geometry permits it.
        nonsynchronous = allowed & (shifts != 0)
        choices = (nonsynchronous if nonsynchronous.any() else allowed).nonzero()
        if not len(choices):
            continue
        offset_index, shift_index = choices[
            torch.randint(len(choices), (), generator=rng)
        ]
        rows.append(row)
        second_centers.append(centers[row, offset_index])
        second_phases.append(data["phase"][row] + shifts[shift_index])

    if not rows:
        raise ValueError(
            "No saved maps admit two moving obstacles with the required clearances"
        )
    selected = {
        key: [values[row] for row in rows]
        for key, values in source["positions"].items()
    }
    selected["second_center"] = torch.stack(second_centers).tolist()
    selected["second_phase"] = torch.stack(second_phases).tolist()
    return selected, [row + 1 for row in rows]


def make_eval_env(exp, data, mode):
    config = dict(exp.task.config)
    config.pop("separate_time_limit", False)
    limit = config.pop("max_steps")
    scenario = CrossingScenario(data, mode)
    env = VmasEnv(
        scenario=scenario,
        num_envs=len(data["start"]),
        continuous_actions=True,
        seed=SEED,
        device="cpu",
        categorical_actions=True,
        clamp_actions=True,
        **config,
    )
    env = TransformedEnv(env, StepCounter(max_steps=limit))
    if exp.model_config.is_rnn:
        env = _add_rnn_transforms(lambda: env, exp.group_map, exp.model_config)()
    return env


def rollout(exp, data, mode, *, episode_groups=None):
    env = make_eval_env(exp, data, mode)
    try:
        torch.manual_seed(SEED)
        scene = env.scenario
        initial = env.reset()
        obs0 = initial["agents", "observation"][:, 0]
        torch.testing.assert_close(obs0[:, :2], data["start"])
        assert obs0.shape[-1] == exp.observation_spec["agents", "observation"].shape[-1]
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            traj = env.rollout(
                exp.max_steps,
                policy=exp.policy,
                auto_cast_to_device=True,
                break_when_any_done=False,
                auto_reset=False,
                tensordict=initial,
            )
        obs = traj["next", "agents", "observation"][:, :, 0]
        pos = obs[..., :2]
        done = traj["next", "done"].squeeze(-1)
        valid = (done.long().cumsum(dim=1) - done.long()) == 0
        reached = ((obs[..., 4:6].norm(dim=-1) < scene.goal.shape.radius) & valid).any(
            dim=1
        )
        touch_distance = (
            scene.agent_radius + scene.obstacle_radius + scene.min_collision_distance
        )
        static_dist = (
            (pos.unsqueeze(2) - data["obstacles"][:, None]).norm(dim=-1).amin(dim=-1)
        )
        static_hit = ((static_dist <= touch_distance) & valid).any(dim=1)
        steps = torch.arange(1, obs.shape[1] + 1)[:, None]
        scheduled = scene.motion_position(steps).transpose(0, 1)
        if mode == "absent":
            extra_hit = torch.zeros_like(static_hit)
        else:
            extra_pos = traj["next", "agents", "info", "crossing_obstacle_pos"][:, :, 0]
            expected = (
                scene.motion_position(0)[:, None].expand_as(scheduled)
                if mode == "stationary"
                else scheduled
            )
            torch.testing.assert_close(extra_pos[valid], expected[valid])
            extra_hit = (
                ((pos - extra_pos).norm(dim=-1) <= touch_distance) & valid
            ).any(dim=1)
        projected_hit = (
            ((pos - scheduled).norm(dim=-1) <= touch_distance) & valid
        ).any(dim=1)
        extra_metrics = {}
        if mode == "moving_two":
            actual = traj["next", "agents", "info", "second_crossing_obstacle_pos"][
                :, :, 0
            ]
            expected = scene.second_motion_position(steps).transpose(0, 1)
            torch.testing.assert_close(actual[valid], expected[valid])
            assert (
                (actual - extra_pos).norm(dim=-1)[valid]
                >= 2 * RADIUS + MOVING_PAIR_GAP - 1e-6
            ).all()
            second_hit = (((pos - actual).norm(dim=-1) <= touch_distance) & valid).any(
                dim=1
            )
            extra_metrics = {
                "first_moving_collision": extra_hit.float().mean().item(),
                "second_moving_collision": second_hit.float().mean().item(),
            }
            extra_hit = extra_hit | second_hit
        collision = static_hit | extra_hit
        success = reached & ~collision
        jumps = traj["agents", "action"][:, :, 0].diff(dim=1).norm(dim=-1)

        def summarize(mask):
            successful = mask & success
            changes = jumps[valid[:, 1:] & successful[:, None]]
            return {
                "episodes": int(mask.sum()),
                "safe_arrival": success[mask].float().mean().item(),
                "timeout": (~reached[mask]).float().mean().item(),
                "any_collision": collision[mask].float().mean().item(),
                "static_collision": static_hit[mask].float().mean().item(),
                "extra_collision": extra_hit[mask].float().mean().item(),
                "success_steps": valid[successful].sum(dim=1).float().mean().item()
                if successful.any()
                else None,
                "success_action_jump_p95": changes.quantile(0.95).item()
                if changes.numel()
                else None,
            }

        metrics = summarize(torch.ones_like(success)) | extra_metrics
        if episode_groups is not None:
            metrics["episode_groups"] = {
                name: summarize(mask) for name, mask in episode_groups.items()
            }
        return metrics, success, projected_hit
    finally:
        env.close()


def evaluate(checkpoint, maps):
    data = {key: torch.tensor(values) for key, values in maps.items()}
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="crossing-policy-") as folder:
        exp = Experiment.reload_from_file(
            str(checkpoint),
            experiment_patch={
                "save_folder": folder,
                "loggers": [],
                "evaluation": False,
                "create_json": False,
                "render": False,
                "evaluation_episodes": len(data["start"]),
                "sampling_device": "cpu",
                "train_device": "cpu",
                "buffer_device": "cpu",
                "restore_map_location": "cpu",
            },
        )
        try:
            exp.policy.eval()
            assert (
                exp.total_frames == 3_000_000 and exp.task.config["obs_mode"] == "lidar"
            )
            if "second_center" in data:
                moving, moving_safe, _ = rollout(exp, data, "moving")
                moving_two, moving_two_safe, _ = rollout(exp, data, "moving_two")
                moving_two["lost_safe_arrivals_vs_one"] = (
                    (moving_safe & ~moving_two_safe).sum().item()
                )
                moving_two["gained_safe_arrivals_vs_one"] = (
                    (~moving_safe & moving_two_safe).sum().item()
                )
                return {"moving": moving, "moving_two": moving_two}
            without, baseline_safe, projected_hit = rollout(exp, data, "absent")
            stationary, _, _ = rollout(exp, data, "stationary")
            moving, moving_safe, _ = rollout(exp, data, "moving")
            threatened = projected_hit & baseline_safe
            moving["would_conflict_on_original_path"] = int(threatened.sum())
            moving["safe_arrivals_among_conflicts"] = int(
                (threatened & moving_safe).sum()
            )
            return {"absent": without, "stationary": stationary, "moving": moving}
        finally:
            exp.close()


def run(args):
    if args.output is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        prefix = (
            "two_moving_obstacles_" if args.second_obstacle_from else "moving_obstacle_"
        )
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=DEFAULT_OUTPUT_DIR))
    else:
        output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    modes = MODES
    metadata = {}
    if args.second_obstacle_from:
        source = json.loads(args.second_obstacle_from.read_text())
        maps, map_numbers = add_second_obstacle(source)
        available = len(map_numbers)
        modes = TWO_OBSTACLE_MODES
        metadata = {
            "source_maps": str(args.second_obstacle_from.resolve()),
            "source_map_count": len(source["positions"]["start"]),
            "source_map_numbers": map_numbers,
            "second_obstacle_seed": SECOND_OBSTACLE_SEED,
            "minimum_obstacle_edge_gap": MOVING_PAIR_GAP,
        }
        print(
            f"Pairing one and two moving obstacles on {available} of {metadata['source_map_count']} saved maps",
            flush=True,
        )
    else:
        maps, available = build_maps(args.maps)
    map_file = output / "maps.json"
    map_file.write_text(
        json.dumps(
            {
                "seed": SEED,
                "eligible_maps": available,
                "endpoint_clearance": CLEARANCE,
                "obstacle_radius": RADIUS,
                "half_travel": AMPLITUDE,
                "period_seconds": PERIOD,
                **metadata,
                "positions": maps,
            },
            indent=2,
        )
        + "\n"
    )
    report = json.loads(args.checkpoint_report.read_text())
    jobs = [
        (group, entry)
        for group, entries in report["rows"].items()
        if not args.second_obstacle_from or group in BASELINE_MODELS
        for entry in entries
    ]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )

    def measure(job):
        group, row = job
        name = f"{group}_s{row['seed']}"
        result_path = output / f"{name}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(args.checkpoint_report.resolve()),
            str(output),
            "--worker",
            row["checkpoint"],
            "--result",
            str(result_path),
        ]
        with (output / f"{name}.log").open("w") as log:
            subprocess.run(
                command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        result = json.loads(result_path.read_text())
        print(
            name,
            {key: round(value["safe_arrival"], 3) for key, value in result.items()},
            flush=True,
        )
        return group, {
            "seed": row["seed"],
            "checkpoint": row["checkpoint"],
            "metrics": result,
        }

    rows = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, row in pool.map(measure, jobs):
            rows.setdefault(group, []).append(row)

    summary = {}
    for group, entries in rows.items():
        summary[group] = {}
        for mode in modes:
            metrics = [entry["metrics"][mode] for entry in entries]
            summary[group][mode] = {}
            for key in metrics[0]:
                values = [item[key] for item in metrics if item[key] is not None]
                summary[group][mode][key] = {
                    "mean": mean(values),
                    "sd": stdev(values) if len(values) > 1 else None,
                }
    (output / "comparison.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2) + "\n"
    )
    print(f"Saved results to {output / 'comparison.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_report", type=Path)
    parser.add_argument(
        "output", type=Path, nargs="?", help="Override the default output directory."
    )
    parser.add_argument("--maps", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--second-obstacle-from", type=Path, metavar="MAPS_JSON")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        maps = json.loads((args.output / "maps.json").read_text())["positions"]
        args.result.write_text(json.dumps(evaluate(args.worker, maps)))
    else:
        torch.set_num_threads(1)
        run(args)
