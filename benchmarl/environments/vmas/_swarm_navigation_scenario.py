"""Flexible, connected swarm navigation with static and moving obstacles."""

import math

import torch
from torchrl.envs import StepCounter
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import LINE_MIN_DIST, Color

from .swarm_navigation import LAYOUTS, LIDAR_RAYS, N_AGENTS, NEIGHBOR_COUNT, TaskConfig


class SwarmStepCounter(StepCounter):
    def _step(self, tensordict, next_tensordict):
        result = super()._step(tensordict, next_tensordict)
        result["truncated"] = result["truncated"] & ~result["terminated"]
        return result


class SwarmWorld(World):
    """Sample the swarm at the VMAS force evaluation points and final state."""

    def __init__(self, *args, sample, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample = sample

    def step(self):
        self.substep_index = 0
        super().step()
        self.sample(1.0)

    # VMAS calls this hook immediately before each integration substep.
    def _apply_vectorized_enviornment_force(self):
        self.sample(self.substep_index / self._substeps)
        self.substep_index += 1
        super()._apply_vectorized_enviornment_force()


def connecting_radius(distances):
    """Find the maximum pairwise minimum-bottleneck path distance."""
    bottlenecks = distances
    for index in range(distances.shape[-1]):
        via = torch.maximum(
            bottlenecks[..., :, index, None], bottlenecks[..., None, index, :]
        )
        bottlenecks = torch.minimum(bottlenecks, via)
    return bottlenecks.amax(dim=(-2, -1))


class Scenario(BaseScenario):
    agent_radius = 0.10
    circle_radius = 0.16
    blocker_radius = 0.10
    peer_margin = 0.06
    obstacle_margin = 0.04
    contact_tolerance = LINE_MIN_DIST
    dt = 0.1
    door_depth = 0.18
    corridor_depth = 1.4

    def make_world(self, batch_dim, device, **kwargs):
        self.config = TaskConfig(**kwargs)
        cfg = self.config
        self.set_layout(cfg.layout)
        self.set_curriculum_stage(2)
        if not 0 < cfg.cohesion_soft < cfg.cohesion_limit <= cfg.neighbor_range:
            raise ValueError(
                "Require 0 < cohesion_soft < cohesion_limit <= neighbor_range."
            )
        if (
            min(cfg.lidar_range, cfg.goal_radius, cfg.goal_speed, cfg.goal_hold_steps)
            <= 0
        ):
            raise ValueError(
                "Sensor range, goal radius, speed and hold time must be positive."
            )
        self.viewer_zoom = 2.65
        world = SwarmWorld(
            batch_dim,
            device,
            x_semidim=2.55,
            y_semidim=2.55,
            dt=self.dt,
            substeps=5,
            collision_force=500,
            sample=self.sample_physics,
        )
        self.agent_indices = {}
        for index, color in enumerate(
            (Color.BLUE, Color.ORANGE, Color.PURPLE, Color.PINK)
        ):
            agent = Agent(
                name=f"agent_{index}",
                collide=True,
                rotatable=False,
                color=color,
                shape=Sphere(self.agent_radius),
                max_speed=0.55,
                dynamics=Holonomic(),
                sensors=[
                    Lidar(
                        world,
                        n_rays=LIDAR_RAYS,
                        max_range=cfg.lidar_range,
                        entity_filter=lambda entity: entity.collide,
                        render=False,
                    )
                ],
            )
            world.add_agent(agent)
            self.agent_indices[agent.name] = index

        def landmark(name, shape, color, collide=True):
            entity = Landmark(name=name, shape=shape, color=color, collide=collide)
            world.add_landmark(entity)
            return entity

        self.goal = landmark(
            "goal", Sphere(cfg.goal_radius), Color.GREEN, collide=False
        )
        self.circles = [
            landmark(f"circle_{index}", Sphere(self.circle_radius), Color.RED)
            for index in range(3)
        ]
        self.blocker = landmark("blocker", Sphere(self.blocker_radius), Color.GRAY)
        self.boxes = [
            landmark(f"boundary_{index}", Box(length=0.18, width=5.2), Color.GRAY)
            for index in range(4)
        ] + [
            landmark(f"{name}_{index}", Box(length=depth, width=3.0), Color.RED)
            for name, depth in (
                ("door", self.door_depth),
                ("corridor", self.corridor_depth),
            )
            for index in range(2)
        ]
        self.box_dims = torch.tensor(
            [[box.shape.length, box.shape.width] for box in self.boxes],
            device=device,
        )
        self.box_centers = torch.zeros(batch_dim, len(self.boxes), 2, device=device)
        self.box_half_extents = torch.zeros_like(self.box_centers)
        self.circle_centers = torch.zeros(
            batch_dim, len(self.circles), 2, device=device
        )
        self.layout_index = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.tick = torch.zeros_like(self.layout_index)
        self.hold_count = torch.zeros_like(self.tick)
        self.gap_width = torch.zeros(batch_dim, device=device)
        self.gap_offset = torch.zeros_like(self.gap_width)
        self.rotation = torch.zeros(batch_dim, 2, 2, device=device)
        self.blocker_phase = torch.zeros_like(self.gap_width)
        self.blocker_period = torch.ones_like(self.gap_width)
        self.blocker_crossing_x = torch.zeros_like(self.gap_width)
        self.has_blocker = torch.zeros_like(self.tick, dtype=torch.bool)
        self.distance = torch.zeros_like(self.gap_width)
        self.bottleneck = torch.zeros_like(self.distance)
        self.success = torch.zeros_like(self.has_blocker)
        self.failure = torch.zeros_like(self.has_blocker)
        self.disconnected = torch.zeros_like(self.has_blocker)
        self.self_mask = torch.eye(N_AGENTS, dtype=torch.bool, device=device)
        self.clearance = torch.full((batch_dim, N_AGENTS, 3), torch.inf, device=device)
        self.reward_terms = {
            name: torch.zeros_like(self.clearance[..., 0])
            for name in (
                "progress_reward",
                "cohesion_reward",
                "proximity_reward",
                "time_reward",
                "terminal_reward",
            )
        }
        self.step_reward = torch.zeros_like(self.clearance[..., 0])
        return world

    def set_layout(self, layout, *, gap_range=None):
        if layout not in (*LAYOUTS, "mixed"):
            raise ValueError(f"Unknown swarm layout {layout!r}.")
        if gap_range is not None and not 0.30 <= gap_range[0] <= gap_range[1] <= 0.65:
            raise ValueError("Swarm opening widths must be in [0.30, 0.65].")
        self.layout = layout
        self.gap_range = gap_range

    def set_curriculum_stage(self, stage):
        if stage not in (0, 1, 2):
            raise ValueError(f"Unknown swarm curriculum stage {stage!r}.")
        self.curriculum_stage = stage

    def reset_world_at(self, env_index=None):
        rows = slice(None) if env_index is None else slice(env_index, env_index + 1)
        batch = self.tick[rows].numel()
        device = self.world.device
        if self.layout == "mixed":
            layout_counts = (2, 4, len(LAYOUTS))
            layouts = torch.randint(
                layout_counts[self.curriculum_stage], (batch,), device=device
            )
        else:
            layouts = torch.full((batch,), LAYOUTS.index(self.layout), device=device)
        self.layout_index[rows] = layouts
        turns = torch.randint(4, (batch,), device=device)
        rotations = self.rotation.new_tensor(
            [
                [[1, 0], [0, 1]],
                [[0, -1], [1, 0]],
                [[-1, 0], [0, -1]],
                [[0, 1], [-1, 0]],
            ]
        )
        rotation = rotations[turns]
        self.rotation[rows] = rotation

        def uniform(shape, lower, upper):
            return torch.rand(shape, device=device) * (upper - lower) + lower

        def rotate(points):
            return points @ rotation.transpose(1, 2)

        def place(entity, pos):
            entity.set_pos(pos if env_index is None else pos[0], env_index)

        starts = rotation.new_tensor(
            [
                [-0.13, -0.13],
                [-0.13, 0.13],
                [0.13, -0.13],
                [0.13, 0.13],
            ]
        )
        order = torch.rand(batch, N_AGENTS, device=device).argsort(dim=1)
        starts = starts[order] + uniform((batch, N_AGENTS, 2), -0.018, 0.018)
        starts[..., 0] -= 1.78
        starts = rotate(starts)
        goal = rotate(rotation.new_tensor([[1.78, 0.0]]).expand(batch, 1, 2))[:, 0]
        for agent, pos in zip(self.world.agents, starts.unbind(dim=1)):
            place(agent, pos)
        place(self.goal, goal)

        circles = rotation.new_tensor([[-0.80, 0.13], [0.05, -0.17], [0.85, 0.19]])
        circles = rotate(
            circles + uniform((batch, len(self.circles), 2), -0.055, 0.055)
        )
        circles.masked_fill_((layouts != 1)[:, None, None], 9.0)
        self.circle_centers[rows] = circles
        for entity, pos in zip(self.circles, circles.unbind(dim=1)):
            place(entity, pos)

        door = (layouts == 2) | (layouts == 5)
        corridor = (layouts == 3) | (layouts == 6)
        low_width = (
            0.42 if self.layout == "mixed" and self.curriculum_stage == 1 else 0.30
        )
        opening = uniform((batch,), *(self.gap_range or (low_width, 0.65)))
        offset = uniform((batch,), -0.28, 0.28)
        self.gap_width[rows] = torch.where(door | corridor, opening, 0)
        self.gap_offset[rows] = torch.where(door | corridor, offset, 0)
        span = 1.5 + opening / 2
        gate_y = torch.stack((offset - span, offset + span), dim=1)
        gate = torch.stack((torch.zeros_like(gate_y), gate_y), dim=-1)
        boundary = rotation.new_tensor([[-2.48, 0], [2.48, 0], [0, -2.48], [0, 2.48]])
        boxes = rotate(torch.cat((boundary.expand(batch, -1, -1), gate, gate), dim=1))
        boxes[:, 4:6].masked_fill_(~door[:, None, None], 9.0)
        boxes[:, 6:8].masked_fill_(~corridor[:, None, None], 9.0)
        quarter_turns = turns[:, None] + turns.new_tensor([0, 0, 1, 1, 0, 0, 0, 0])
        self.box_centers[rows] = boxes
        self.box_half_extents[rows] = 0.5 * torch.where(
            (quarter_turns % 2 == 0)[..., None],
            self.box_dims,
            self.box_dims.flip(-1),
        )
        angles = quarter_turns.to(self.distance.dtype) * (math.pi / 2)
        for entity, pos, angle in zip(
            self.boxes, boxes.unbind(1), angles.unsqueeze(-1).unbind(1)
        ):
            place(entity, pos)
            entity.set_rot(angle if env_index is None else angle[0], env_index)

        self.tick[rows] = 0
        self.has_blocker[rows] = layouts >= LAYOUTS.index("moving_open")
        self.blocker_phase[rows] = uniform((batch,), 0, 2 * math.pi)
        self.blocker_period[rows] = uniform((batch,), 8, 12)
        self.blocker_crossing_x[rows] = torch.where(door | corridor, -1.08, 0)
        place(self.blocker, self.blocker_position(0.0, rows))
        self.distance[rows] = self.team_distance(starts, goal)
        self.clearance[rows] = torch.inf
        self.bottleneck[rows] = connecting_radius(torch.cdist(starts, starts))
        for value in (
            self.hold_count,
            self.success,
            self.failure,
            self.disconnected,
            self.step_reward,
            *self.reward_terms.values(),
        ):
            value[rows] = 0

    def blocker_position(self, time, rows=slice(None)):
        y = self.gap_offset[rows] + 0.48 * torch.sin(
            (2 * math.pi) * time / self.blocker_period[rows] + self.blocker_phase[rows]
        )
        position = torch.stack((self.blocker_crossing_x[rows], y), dim=-1)
        position = (self.rotation[rows] @ position.unsqueeze(-1)).squeeze(-1)
        return position.masked_fill(~self.has_blocker[rows, None], 9.0)

    def team_distance(self, pos, goal):
        distances = (
            (pos - goal[:, None]).norm(dim=-1) - self.config.goal_radius
        ).clamp_min(0)
        return 0.7 * distances.mean(dim=-1) + 0.3 * distances.amax(dim=-1)

    def pre_step(self):
        self.clearance.fill_(torch.inf)
        self.bottleneck.zero_()

    def sample_physics(self, fraction):
        blocker = self.blocker_position((self.tick + fraction) * self.dt)
        self.blocker.set_pos(blocker, None)
        pos = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        distances = torch.cdist(pos, pos)
        peer = (
            distances.masked_fill(self.self_mask, torch.inf).amin(-1)
            - 2 * self.agent_radius
        )
        circle = (
            torch.cdist(pos, self.circle_centers).amin(-1)
            - self.agent_radius
            - self.circle_radius
        )
        box_offset = (
            pos[:, :, None] - self.box_centers[:, None]
        ).abs() - self.box_half_extents[:, None]
        box_distance = box_offset.clamp_min(0).norm(dim=-1) + box_offset.amax(
            -1
        ).clamp_max(0)
        wall = box_distance.amin(-1) - self.agent_radius
        moving = (
            (pos - blocker[:, None]).norm(dim=-1)
            - self.agent_radius
            - self.blocker_radius
        )
        minimum = torch.stack((peer, torch.minimum(circle, wall), moving), dim=-1)
        self.clearance.copy_(torch.minimum(self.clearance, minimum))
        self.bottleneck.copy_(
            torch.maximum(self.bottleneck, connecting_radius(distances))
        )

    def post_step(self):
        cfg = self.config
        self.tick.add_(1)
        pos = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        vel = torch.stack([agent.state.vel for agent in self.world.agents], dim=1)
        distance = self.team_distance(pos, self.goal.state.pos)
        self.disconnected.copy_(self.bottleneck > cfg.cohesion_limit)
        failed = self.disconnected | (self.clearance <= self.contact_tolerance).any(
            (1, 2)
        )
        settled = (distance == 0) & (vel.norm(dim=-1) < cfg.goal_speed).all(1) & ~failed
        self.hold_count.copy_(torch.where(settled, self.hold_count + 1, 0))
        succeeded = self.hold_count >= cfg.goal_hold_steps
        active = ~self.done()
        self.failure.logical_or_(active & failed)
        self.success.logical_or_(active & succeeded)
        cohesion_risk = (
            (self.bottleneck - cfg.cohesion_soft)
            / (cfg.cohesion_limit - cfg.cohesion_soft)
        ).clamp(0, 1)
        peer_risk = 1 - self.clearance[..., 0] / self.peer_margin
        obstacle_risk = 1 - self.clearance[..., 1:].amin(-1) / self.obstacle_margin
        risk = torch.maximum(peer_risk, obstacle_risk).clamp(0, 1)
        progress = cfg.progress_weight * (self.distance - distance)
        terminal = cfg.success_reward * succeeded - cfg.failure_penalty * failed
        terms = self.reward_terms
        terms["progress_reward"].copy_((active * progress)[:, None])
        terms["cohesion_reward"].copy_(
            (-cfg.cohesion_penalty * active * cohesion_risk)[:, None]
        )
        terms["proximity_reward"].copy_(-cfg.proximity_penalty * active[:, None] * risk)
        terms["time_reward"].copy_((-cfg.step_cost * active)[:, None])
        terms["terminal_reward"].copy_((active * terminal)[:, None])
        self.step_reward.copy_(sum(terms.values()))
        self.distance.copy_(distance)

    def observation(self, agent):
        index = self.agent_indices[agent.name]
        pos = torch.stack([other.state.pos for other in self.world.agents], dim=1)
        vel = torch.stack([other.state.vel for other in self.world.agents], dim=1)
        rel_pos = pos - agent.state.pos[:, None]
        rel_vel = vel - agent.state.vel[:, None]
        distances = rel_pos.norm(dim=-1).masked_fill(self.self_mask[index], torch.inf)
        order = distances.argsort(dim=-1, stable=True)[:, :NEIGHBOR_COUNT]
        valid = distances.gather(1, order) <= self.config.neighbor_range
        neighbors = torch.cat((rel_pos, rel_vel), dim=-1).gather(
            1,
            order.unsqueeze(-1).expand(-1, -1, 4),
        )
        slots = torch.cat(
            (
                neighbors.masked_fill(~valid.unsqueeze(-1), 0),
                valid.unsqueeze(-1).to(neighbors.dtype),
            ),
            dim=-1,
        )
        scan = (1 - agent.sensors[0].measure() / self.config.lidar_range).clamp(0, 1)
        return torch.cat(
            (
                agent.state.vel,
                self.goal.state.pos - agent.state.pos,
                scan,
                slots.flatten(1),
            ),
            dim=-1,
        )

    def reward(self, agent):
        return self.step_reward[:, self.agent_indices[agent.name]]

    def done(self):
        return self.success | self.failure

    def info(self, agent):
        index = self.agent_indices[agent.name]
        clearance = self.clearance[:, index]
        contact = (clearance <= self.contact_tolerance).float()
        return {
            "success": self.success.float(),
            "failure": self.failure.float(),
            "disconnected": self.disconnected.float(),
            "peer_contact": contact[:, 0],
            "static_contact": contact[:, 1],
            "dynamic_contact": contact[:, 2],
            "min_clearance": clearance.amin(-1).clamp_max(self.config.lidar_range),
            "connectivity_margin": self.config.cohesion_limit - self.bottleneck,
            "goal_hold_steps": self.hold_count.float(),
            "gap_width": self.gap_width,
            "layout_index": self.layout_index.float(),
            **{name: value[:, index] for name, value in self.reward_terms.items()},
        }
