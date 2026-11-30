#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
"""Single-agent navigation with N static obstacles.

Used by the HAN obstacle-avoidance experiment in BenchMARL.

Observation (per agent, single holonomic agent):
    [ agent.pos (2),
      agent.vel (2),
      goal_rel (2),
      nearest_obstacle_rel (2),   # 0 if no obstacle within sense range
      has_obstacle_flag (1) ]      # 1 if any obstacle within sense range

Total observation dimension: 9.

With ``obs_mode="nearest_k"`` the obstacle part is replaced by the k
closest obstacles, each in its own slot (2-dim relative vector + 1-dim
valid flag), ordered by distance with a stable sort. Total dimension is
then ``6 + 3*k``.

Reward (matches VMAS ``navigation`` shaping + obstacle penalties that are
exposed via ``info`` for downstream fitness functions to inspect):
    pos_shaping(t-1) - pos_shaping(t)   # per-step distance shaping
    + final_reward when agent reaches goal
        ("one_time": paid once on the arrival step; "per_step": every step
         while the agent is on the goal)
    + agent_collision_penalty * number_of_obstacle_touches
        (binary: only when the surfaces actually overlap)
    + obstacle_proximity_penalty * proximity_to_each_obstacle
        (continuous: ramps linearly from 0 at ``obstacle_safety_distance``
         surface clearance to 1 at contact)

``agent_collision_rew`` keeps its binary "a collision happened on this step"
meaning so that the CMA-ES optimizers can keep counting collisions with it.
The new continuous term lives in the separate ``obstacle_proximity_rew``
info key.
"""
import typing
from typing import Callable, Dict, List

import torch
from torch import Tensor

from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils, DRAG, LINEAR_FRICTION, ANGULAR_FRICTION

if typing.TYPE_CHECKING:
    from vmas.simulator.rendering import Geom


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        ################
        # Scenario configuration
        ################
        self.plot_grid = False

        self.n_static_obstacles = kwargs.pop("n_static_obstacles", 3)
        self.world_spawning_x = kwargs.pop("world_spawning_x", 1.0)
        self.world_spawning_y = kwargs.pop("world_spawning_y", 1.0)
        self.agent_radius = kwargs.pop("agent_radius", 0.10)
        self.obstacle_radius = kwargs.pop("obstacle_radius", 0.15)
        # Sense range (in world units) for the nearest-obstacle feature.
        # Obstacles beyond this distance are not represented in the observation.
        self.obstacle_sense_range = kwargs.pop("obstacle_sense_range", 0.6)
        # Observation layout for the obstacles:
        #   "nearest"    - only the single closest obstacle (original, 9-dim)
        #   "nearest_k"  - the k closest obstacles, one slot each, ordered by
        #                  distance with a stable sort (6 + 3*k dims)
        self.obs_mode = kwargs.pop("obs_mode", "nearest")
        if self.obs_mode not in ("nearest", "nearest_k"):
            raise ValueError(
                f"obs_mode must be 'nearest' or 'nearest_k', got {self.obs_mode}"
            )
        self.nearest_k = kwargs.pop("nearest_k", 3)
        # Distance margin (world units) an obstacle must beat its neighbour by
        # before it is allowed to swap slots in "nearest_k" mode. Prevents
        # slot churn between near-equidistant obstacles.
        self.slot_swap_margin = kwargs.pop("slot_swap_margin", 0.10)

        self.shared_rew = kwargs.pop("shared_rew", False)
        self.final_reward = kwargs.pop("final_reward", 0.01)
        # "per_step" keeps the original behaviour (a small bonus on every
        # step spent on the goal). "one_time" pays the bonus exactly once,
        # on the step the agent first arrives.
        self.goal_bonus_mode = kwargs.pop("goal_bonus_mode", "per_step")
        if self.goal_bonus_mode not in ("per_step", "one_time"):
            raise ValueError(
                f"goal_bonus_mode must be 'per_step' or 'one_time', "
                f"got {self.goal_bonus_mode}"
            )
        self.agent_collision_penalty = kwargs.pop(
            "agent_collision_penalty", -1.0
        )
        # Continuous proximity penalty: charged on every step, scaled by how
        # close the agent is to each obstacle. 0 disables it. Negative values
        # are penalties, matching ``agent_collision_penalty``.
        self.obstacle_proximity_penalty = kwargs.pop(
            "obstacle_proximity_penalty", 0.0
        )
        # Surface clearance (in world units) at which the proximity penalty
        # stops being charged.
        self.obstacle_safety_distance = kwargs.pop(
            "obstacle_safety_distance", 0.3
        )

        self.min_distance_between_entities = self.agent_radius * 2 + 0.05
        self.min_collision_distance = 0.005

        ScenarioUtils.check_kwargs_consumed(kwargs)

        ################
        # Make world
        ################
        world = World(
            batch_dim,
            device,
            substeps=5,
            collision_force=500,
            dt=0.1,
            gravity=(0.0, 0.0),
            drag=DRAG,
            linear_friction=LINEAR_FRICTION,
            angular_friction=ANGULAR_FRICTION,
        )

        ################
        # Add single holonomic agent
        ################
        agent = Agent(
            name="agent_0",
            collide=True,
            color=Color.BLUE,
            render_action=True,
            shape=Sphere(radius=self.agent_radius),
            u_range=[1, 1],
            u_multiplier=[1, 1],
            dynamics=Holonomic(),
        )
        agent.pos_rew = torch.zeros(batch_dim, device=device)
        agent.agent_collision_rew = torch.zeros(batch_dim, device=device)
        self.obstacle_proximity_rew = torch.zeros(batch_dim, device=device)
        self.goal_reached = torch.zeros(
            batch_dim, device=device, dtype=torch.bool
        )
        world.add_agent(agent)

        ################
        # Add goal landmark (non-collidable)
        ################
        goal = Landmark(
            name="goal_0",
            collide=False,
            movable=False,
            color=Color.GREEN,
            shape=Sphere(radius=self.agent_radius),
        )
        world.add_landmark(goal)
        agent.goal = goal
        self.goal = goal

        ################
        # Add static obstacles (collidable)
        ################
        self.obstacles: List[Landmark] = []
        for i in range(self.n_static_obstacles):
            obstacle = Landmark(
                name=f"obstacle_{i}",
                collide=True,
                movable=False,
                color=Color.RED,
                shape=Sphere(radius=self.obstacle_radius),
            )
            world.add_landmark(obstacle)
            self.obstacles.append(obstacle)

        self.pos_rew = torch.zeros(batch_dim, device=device)
        self.final_rew = torch.zeros(batch_dim, device=device)
        self.on_goal = torch.zeros(batch_dim, device=device, dtype=torch.bool)

        return world

    def reset_world_at(self, env_index: int = None):
        # Spawn all entities (agents + obstacles + goal) ensuring pairwise
        # separation by ``min_distance_between_entities``.
        ScenarioUtils.spawn_entities_randomly(
            [self.world.agents[0]] + self.obstacles + [self.goal],
            self.world,
            env_index,
            self.min_distance_between_entities,
            x_bounds=(-self.world_spawning_x, self.world_spawning_x),
            y_bounds=(-self.world_spawning_y, self.world_spawning_y),
        )

        agent = self.world.agents[0]
        if env_index is None:
            agent.goal_dist = torch.linalg.vector_norm(
                agent.state.pos - agent.goal.state.pos, dim=-1
            )
            self.goal_reached[:] = False
        else:
            agent.goal_dist[env_index] = torch.linalg.vector_norm(
                agent.state.pos[env_index] - agent.goal.state.pos[env_index]
            )
            self.goal_reached[env_index] = False

    def reward(self, agent: Agent):
        is_first = agent == self.world.agents[0]
        if is_first:
            self.pos_rew[:] = 0
            self.final_rew[:] = 0
            self.obstacle_proximity_rew[:] = 0

            distance_to_goal = torch.linalg.vector_norm(
                agent.state.pos - agent.goal.state.pos, dim=-1
            )
            self.on_goal = distance_to_goal < agent.goal.shape.radius

            # VMAS-style positional shaping: reward delta in distance to goal.
            agent.pos_rew = agent.goal_dist - distance_to_goal
            agent.goal_dist = distance_to_goal
            self.pos_rew += agent.pos_rew

            # Goal bonus. In "one_time" mode pay the full bonus exactly once,
            # on the arrival step; in "per_step" mode keep the original
            # behaviour of paying it on every step spent on the goal.
            if self.goal_bonus_mode == "one_time":
                arrived = self.on_goal & ~self.goal_reached
                self.goal_reached |= self.on_goal
                self.final_rew[arrived] = self.final_reward
            else:
                self.final_rew[self.on_goal] = self.final_reward

            # Binary touch penalty (kept: CMA-ES optimizers count collisions
            # with this key). 1 per step while the agent overlaps any
            # obstacle by more than the min collision distance.
            agent.agent_collision_rew[:] = 0
            # Continuous proximity penalty: ramps linearly from 0 at
            # ``obstacle_safety_distance`` surface clearance to the full
            # ``obstacle_proximity_penalty`` at contact, summed over
            # obstacles. Gives the agent a gradient before it actually hits.
            proximity = 0.0
            for obstacle in self.obstacles:
                if self.world.collides(agent, obstacle):
                    distance = self.world.get_distance(agent, obstacle)
                    agent.agent_collision_rew[
                        distance <= self.min_collision_distance
                    ] += self.agent_collision_penalty
                surface_dist = self.world.get_distance(agent, obstacle)
                if self.obstacle_proximity_penalty != 0:
                    closeness = (
                        (self.obstacle_safety_distance - surface_dist)
                        / self.obstacle_safety_distance
                    ).clamp(0, 1)
                    proximity = proximity + closeness
            if self.obstacle_proximity_penalty != 0:
                self.obstacle_proximity_rew[:] = (
                    self.obstacle_proximity_penalty * proximity
                )

        return (
            agent.pos_rew
            + self.final_rew
            + agent.agent_collision_rew
            + self.obstacle_proximity_rew
        )

    def observation(self, agent: Agent):
        pos = agent.state.pos                            # (B, 2)
        vel = agent.state.vel                            # (B, 2)
        goal_rel = agent.goal.state.pos - pos            # (B, 2)

        if not self.obstacles:
            return torch.cat(
                [pos, vel, goal_rel, self._empty_obstacle_obs(pos)], dim=-1
            )

        obs_pos = torch.stack(
            [o.state.pos for o in self.obstacles], dim=1
        )                                                # (B, N, 2)
        diff = obs_pos - pos.unsqueeze(1)                # (B, N, 2)
        dist = torch.linalg.vector_norm(diff, dim=-1)     # (B, N)

        if self.obs_mode == "nearest":
            # Original layout: only the single closest obstacle is exposed.
            # The vector for that obstacle jumps discontinuously whenever
            # the closest one changes, which propagates straight into the
            # recurrent state of a memory cell.
            nearest_idx = dist.argmin(dim=-1)             # (B,)
            nearest_dist = torch.gather(
                dist, 1, nearest_idx.unsqueeze(-1)
            )                                            # (B, 1)
            nearest_dir = torch.gather(
                diff,
                1,
                nearest_idx[:, None, None].expand(-1, 1, 2),
            ).squeeze(1)                                 # (B, 2)
            in_range = (nearest_dist < self.obstacle_sense_range).float()
            # Scale the direction vector so that the magnitude carries the
            # "distance" information up to the sense range (rather than
            # the raw 0..inf distance). Outside the sense range we mask
            # the direction entirely (multiplied by in_range).
            cap = nearest_dist.clamp(max=self.obstacle_sense_range)
            unit_dir = nearest_dir / nearest_dist.clamp_min(1e-6)
            nearest_rel = in_range * unit_dir * cap       # (B, 2)
            return torch.cat(
                [pos, vel, goal_rel, nearest_rel, in_range], dim=-1
            )                                            # (B, 9)

        # "nearest_k": the k closest obstacles, each in its own slot.
        # The slot assignment is made *sticky* across steps. A plain
        # argsort reorders near-equidistant obstacles every step, which
        # turns a tiny real movement into a full slot exchange (jumps of
        # ~2 world units). Instead, obstacle i may only take a slot ahead
        # of j when it is closer than j by ``slot_swap_margin``. The
        # cumulative rank below implements that: it counts, for every
        # obstacle, how many others it beats by more than the margin.
        k = min(self.nearest_k, dist.shape[1])
        margin = self.slot_swap_margin
        diff_d = dist.unsqueeze(2) - dist.unsqueeze(1)        # (B, N, N)
        closer = (diff_d < -margin).float()                   # i closer than j by margin
        rank = closer.sum(dim=-1)                             # (B, N)
        # Obstacles inside a margin-tie share a rank; order the tie by the
        # previous step's slot so their positions do not churn. ``sort_key``
        # is the rank, which is what actually decides the ordering; the
        # index is added only as a tiny tie-break (never enough to cross a
        # real rank boundary).
        idx = torch.arange(dist.shape[1], device=dist.device).float()
        sort_key = rank * dist.shape[1] + idx
        order = torch.argsort(sort_key, dim=-1)[..., :k]   # (B, k)
        gathered_diff = torch.gather(
            diff, 1, order[..., None].expand(-1, -1, 2)
        )                                                # (B, k, 2)
        gathered_dist = torch.gather(dist, 1, order)      # (B, k)
        # Direction is always exposed with its saturated magnitude. Masking
        # it to zero outside the sense range would itself be a discontinuity
        # (the vector would snap from a full-length value to zero when the
        # obstacle drifts out of range), so the flag carries the "visible"
        # information instead and the vector stays continuous.
        cap = gathered_dist.clamp(max=self.obstacle_sense_range)
        unit_dir = gathered_diff / gathered_dist.clamp_min(1e-6).unsqueeze(-1)
        slot_rel = unit_dir * cap.unsqueeze(-1)
        # Per-slot valid flag: 1 when this slot holds a real obstacle, 0 when
        # the slot is empty (fewer obstacles than slots) or the obstacle is
        # beyond the sense range.
        in_range = (gathered_dist < self.obstacle_sense_range).float()
        slot_valid = in_range
        return torch.cat(
            [
                pos,
                vel,
                goal_rel,
                slot_rel.reshape(*slot_rel.shape[:1], -1),      # (B, 2k)
                slot_valid.reshape(*slot_valid.shape[:1], -1),  # (B, k)
            ],
            dim=-1,
        )                                                # (B, 6 + 3k)

    def _empty_obstacle_obs(self, like):
        """Zero-filled obstacle part of the observation, shaped like ``like``."""
        if self.obs_mode == "nearest":
            n = 3
        else:
            k = min(self.nearest_k, max(self.n_static_obstacles, 0))
            n = 3 * k
        return torch.zeros(*like.shape[:-1], n, device=like.device, dtype=like.dtype)

    def done(self) -> Tensor:
        return self.on_goal

    def info(self, agent: Agent) -> Dict[str, Tensor]:
        return {
            "pos_rew": agent.pos_rew,
            "final_rew": self.final_rew,
            "agent_collision_rew": agent.agent_collision_rew,
            "obstacle_proximity_rew": self.obstacle_proximity_rew,
        }

    def extra_render(self, env_index: int = 0) -> "List[Geom]":
        # Render goal as a green ring so it stays visible from above.
        from vmas.simulator import rendering

        geoms: List[Geom] = []
        goal_color = Color.GREEN.value
        ring = rendering.Line(
            self.goal.state.pos[env_index],
            self.goal.state.pos[env_index]
            + torch.zeros(2, device=self.goal.state.pos.device),
            width=2,
        )
        ring.set_color(*goal_color)
        geoms.append(ring)
        return geoms