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

With ``obs_mode="lidar"`` the obstacle part is a 360-degree Lidar that
only sees obstacles: ``n_lidar_rays`` values ``(range - d) / range`` in
[0, 1] (0 = clear, 1 = touching). Total dimension is ``6 + n_lidar_rays``.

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
from vmas.simulator.sensors import Lidar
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
        #   "lidar"      - a 360-degree VMAS Lidar that only sees obstacles
        #                  (6 + n_lidar_rays dims)
        self.obs_mode = kwargs.pop("obs_mode", "nearest")
        if self.obs_mode not in ("nearest", "nearest_k", "lidar"):
            raise ValueError(
                f"obs_mode must be 'nearest', 'nearest_k' or 'lidar', "
                f"got {self.obs_mode}"
            )
        # Lidar settings (only used when obs_mode == "lidar"). With 16 rays
        # an obstacle of radius 0.15 cannot fall between two rays anywhere
        # inside a 0.6 range; 12 rays miss ~5% at the range edge, 8 rays ~37%.
        self.n_lidar_rays = kwargs.pop("n_lidar_rays", 16)
        lidar_range = kwargs.pop("lidar_range", None)
        self.lidar_range = (
            self.obstacle_sense_range if lidar_range is None else lidar_range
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
        sensors = None
        if self.obs_mode == "lidar":
            # Only obstacles: the goal is not collidable, and cast_rays
            # asserts that every entity it sees can collide with the agent.
            sensors = [
                Lidar(
                    world,
                    angle_start=0.0,
                    angle_end=2 * torch.pi,
                    n_rays=self.n_lidar_rays,
                    max_range=self.lidar_range,
                    entity_filter=lambda e: isinstance(e, Landmark)
                    and e.name.startswith("obstacle_"),
                )
            ]
        agent = Agent(
            name="agent_0",
            collide=True,
            color=Color.BLUE,
            render_action=True,
            shape=Sphere(radius=self.agent_radius),
            u_range=[1, 1],
            u_multiplier=[1, 1],
            dynamics=Holonomic(),
            sensors=sensors,
        )
        agent.pos_rew = torch.zeros(batch_dim, device=device)
        agent.agent_collision_rew = torch.zeros(batch_dim, device=device)
        self.obstacle_proximity_rew = torch.zeros(batch_dim, device=device)
        self.goal_reached = torch.zeros(
            batch_dim, device=device, dtype=torch.bool
        )
        # Sticky obstacle-slot assignment for "nearest_k" observations:
        # entry s holds the obstacle index currently in slot s.
        self._slot_ids = None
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
            # Obstacles were re-spawned, so the slot mapping is stale.
            self._slot_ids = None
        else:
            agent.goal_dist[env_index] = torch.linalg.vector_norm(
                agent.state.pos[env_index] - agent.goal.state.pos[env_index]
            )
            self.goal_reached[env_index] = False
            if self._slot_ids is not None:
                # That environment's obstacles were re-spawned, so its slot
                # mapping is stale; mark the row for re-seeding.
                self._slot_ids[env_index] = -torch.ones_like(self._slot_ids[env_index])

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

        if self.obs_mode == "lidar":
            # Ray i points at world angle 2*pi*i/n (a holonomic agent never
            # rotates). measure() is the surface distance, max_range on a
            # miss; invert it so 0 = clear and 1 = touching. The value rises
            # continuously from 0 as an obstacle enters the range.
            dists = agent.sensors[0].measure()           # (B, n_rays)
            lidar = (self.lidar_range - dists) / self.lidar_range
            return torch.cat(
                [pos, vel, goal_rel, lidar.clamp(0, 1)], dim=-1
            )                                            # (B, 6 + n_rays)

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
        #
        # The assignment is *sticky*: an obstacle keeps its slot unless a
        # clearly closer one (closer by more than ``slot_swap_margin``)
        # displaces it. Re-deriving the order from scratch every step would
        # shift every slot behind a single reordering, so a slot could jump
        # to a completely different obstacle even though nothing about that
        # obstacle changed.
        k = min(self.nearest_k, dist.shape[1])
        order = self._assign_slots(dist, k)               # (B, k)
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

    def _assign_slots(self, dist, k):
        """Sticky slot assignment: obstacle index per slot.

        ``dist`` is (B, N) centre distances. The assignment is kept between
        steps in ``self._slot_ids`` (B, N), where entry s is the obstacle
        index currently held by slot s (and entries >= k are the spare
        obstacles). Each step we try to keep every slot's obstacle, and only
        move an obstacle into a slot when it is closer by more than
        ``slot_swap_margin`` than the obstacle that slot holds. That keeps
        the observation continuous: a slot changes only when the obstacle it
        tracks is genuinely overtaken, and then it changes by that
        obstacle's own (small) displacement.
        """
        B, N = dist.shape
        if self._slot_ids is None or self._slot_ids.shape != (B, N):
            # First call (or a full reset): seed with a plain distance order.
            self._slot_ids = torch.argsort(dist, dim=-1, stable=True).to(torch.long).clone()
            return self._slot_ids[..., :k].clone()

        slot_ids = self._slot_ids                              # (B, N)
        # Environments that were reset have an invalid mapping (-1); reseed
        # them with a fresh distance order.
        stale = slot_ids.min(dim=-1).values < 0
        if stale.any():
            fresh = torch.argsort(dist, dim=-1, stable=True)
            slot_ids = torch.where(stale.unsqueeze(1), fresh, slot_ids)
        margin = self.slot_swap_margin
        # Keep a permutation at all times: each obstacle appears in exactly
        # one slot. A greedy pick that allows duplicates would let one
        # obstacle occupy several slots and another disappear entirely.
        #
        # Move an obstacle forward only when it is closer by more than the
        # margin than the obstacle directly ahead of it, and swap the two.
        # Swapping adjacent entries keeps the result a permutation and makes
        # each change a local one-step move (after sorting, the displaced
        # obstacle takes the other's slot).
        d = torch.gather(dist, 1, slot_ids)                      # (B, N) per-slot distance
        for _ in range(N):  # bounded number of bubble passes
            swapped = False
            for s in range(N - 1):
                ahead = d[:, s]
                behind = d[:, s + 1]
                move_up = behind < ahead - margin
                if not bool(move_up.any()):
                    continue
                swapped = True
                ids_s = slot_ids[:, s].clone()
                ids_n = slot_ids[:, s + 1].clone()
                slot_ids[:, s] = torch.where(move_up, ids_n, ids_s)
                slot_ids[:, s + 1] = torch.where(move_up, ids_s, ids_n)
                d_s, d_n = d[:, s].clone(), d[:, s + 1].clone()
                d[:, s] = torch.where(move_up, d_n, d_s)
                d[:, s + 1] = torch.where(move_up, d_s, d_n)
            if not swapped:
                break
        self._slot_ids = slot_ids
        return slot_ids[..., :k].clone()

    def _empty_obstacle_obs(self, like):
        """Zero-filled obstacle part of the observation, shaped like ``like``."""
        if self.obs_mode == "nearest":
            n = 3
        elif self.obs_mode == "lidar":
            n = self.n_lidar_rays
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