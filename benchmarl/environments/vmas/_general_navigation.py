"""VMAS navigation layouts with matched local observations and no scripted priorities."""

import torch
from ._multi_navigation_scenario import Scenario as Navigation
from .general_navigation import LAYOUTS, ALL_LAYOUTS, COURSE_WEIGHTS, TaskConfig
from vmas.simulator.core import World


class NavigationWorld(World):
    """Keep unused slots outside the arena even after VMAS clamps positions."""

    def _integrate_state(self, entity, substep):
        super()._integrate_state(entity, substep)
        if hasattr(entity, "parked_rows"):
            entity.state.pos[entity.parked_rows] = entity.parking_position
            entity.state.vel[entity.parked_rows] = 0


class Scenario(Navigation):
    world_type = NavigationWorld
    progress_window = 20
    minimum_progress = 0.03
    supported_counts = (4, 8, 16)
    obstacle_count = 8

    def make_world(self, batch_dim, device, **kwargs):
        cfg = TaskConfig(**kwargs)
        if cfg.swarm_obs not in ("none", "center", "global", "local") or (
            cfg.swarm_obs != "none" and cfg.layout != "swarm"
        ):
            raise ValueError("Invalid swarm observation mode")
        if (
            cfg.safety_distance <= 0
            or not 0 <= cfg.risk_discount <= 1
            or cfg.closing_cost < 0
            or min(
                cfg.contact_cost,
                cfg.first_contact_cost,
                cfg.proximity_cost,
                cfg.step_cost,
                cfg.stall_cost,
            )
            < 0
        ):
            raise ValueError("Invalid clearance or costs")
        self.fixed_layouts = None
        self.cfg = cfg
        self.safety_distance = cfg.safety_distance
        world = super().make_world(
            batch_dim,
            device,
            n_agents=cfg.n_agents,
            layout=cfg.layout,
            goal_completion="individual",
            lidar_mode="dual",
            lidar_range=cfg.lidar_range,
            scenario_preset="balanced",
            final_reward=cfg.final_reward,
        )
        self.violated = torch.zeros(batch_dim, device=device, dtype=torch.bool)
        self.parked_at = self.goal_distance.new_zeros(batch_dim, self.n_agents, 2)
        self.last_clearance = torch.zeros_like(self.goal_distance)
        self.enabled = torch.ones_like(self.goal_reached)
        self.frames = 0
        self.course_budget = 3002368
        self.mastery_stage = 0
        self.streak = 0
        self.weights = torch.tensor(COURSE_WEIGHTS, device=device, dtype=torch.float)
        self.event = torch.zeros_like(self.tick)
        self.phase_offset = torch.zeros_like(self.motion_sign)
        self.speed = torch.zeros_like(self.motion_sign)
        if cfg.risk_weighted_stall:
            self.visible_risk = torch.zeros_like(self.goal_distance)
        if cfg.stall_cost:
            self.distances = self.goal_distance.new_zeros(
                (batch_dim, self.progress_window, self.n_agents)
            )
        return world

    def set_layout(self, layout):
        if layout not in (
            *ALL_LAYOUTS,
            "mixed",
            "uniform14",
            "curriculum",
            "mastery",
            "early_mix",
            "swarm",
        ) or (layout not in (*LAYOUTS, "mixed") and self.n_agents != 4):
            raise ValueError(layout)
        self.fixed_layouts = None
        self.layout = layout

    def set_course_progress(self, frames, budget):
        if budget <= 0 or frames < 0:
            raise ValueError("Invalid course progress")
        self.frames, self.course_budget = frames, budget

    @property
    def stage(self):
        if self.layout == "mastery":
            return self.mastery_stage
        return min(4, 5 * self.frames // self.course_budget)

    def pre_step(self):
        self.frames += len(self.tick)
        super().pre_step()

    def set_evaluation_layouts(self, layouts=LAYOUTS):
        """Assign an equal-sized consecutive block of environments to each layout."""
        if (
            not layouts
            or len(self.tick) % len(layouts)
            or (self.n_agents != 4 and any(name not in LAYOUTS for name in layouts))
        ):
            raise ValueError("Evaluation batch must divide evenly across layouts")
        self.fixed_layouts = torch.tensor(
            [ALL_LAYOUTS.index(name) for name in layouts], device=self.tick.device
        ).repeat_interleave(len(self.tick) // len(layouts))

    def reset_world_at(self, env_index=None):
        rows = slice(None) if env_index is None else slice(env_index, env_index + 1)
        b = self.tick[rows].numel()
        n = self.n_agents
        device = self.tick.device

        def rand(*shape):
            return torch.rand(b, *shape, device=device)

        self.violated[rows] = False
        self.tick[rows] = 0
        if self.layout == "swarm":
            draw = len(ALL_LAYOUTS)
        elif self.layout in ("curriculum", "mastery", "early_mix"):
            weights = self.weights[self.stage]
            if self.layout == "early_mix" and self.stage < 3:
                weights = 0.7 * weights + 0.3 * self.weights[4]
            draw = torch.multinomial(weights, b, replacement=True)
        elif self.layout in ("mixed", "uniform14"):
            draw = torch.randint(
                len(LAYOUTS if self.layout == "mixed" else ALL_LAYOUTS),
                (b,),
                device=device,
            )
        else:
            draw = ALL_LAYOUTS.index(self.layout)
        self.layout_index[rows] = draw
        if self.fixed_layouts is not None:
            self.layout_index[rows] = self.fixed_layouts[rows]
        idx = self.layout_index[rows]
        self.mask_start[rows] = torch.randint(24, 54, (b,), device=device)
        self.mask_length[rows] = torch.randint(6, 15, (b,), device=device)
        self.phase_offset[rows] = rand() * 2 * torch.pi
        self.speed[rows] = 0.45 + rand() * 0.55
        # A quarter turn preserves clearance to the square arena boundary.
        angle = torch.randint(4, (b,), device=device) * torch.pi / 2
        c, s = angle.cos(), angle.sin()
        rot = torch.stack((c, -s, s, c), -1).view(b, 2, 2)
        self.rotation[rows] = rot
        slots = rand(n).argsort(1)
        theta = (slots + 0.18 * (rand(n) - 0.5)) * 2 * torch.pi / n + rand(
            1
        ) * 2 * torch.pi

        def ring(a):
            return torch.stack((a.cos(), a.sin()), -1) * (1.06 + 0.36 * rand(n, 1))

        starts = ring(theta)
        # Open maps use randomly shifted angular destinations, with
        # a nonzero cyclic displacement to exclude already-complete starts.
        shift = torch.randint(1, n, (b, 1), device=device)
        target_angle = theta + torch.where(
            idx[:, None] == 0, shift * 2 * torch.pi / n, torch.pi
        )
        goals = ring(target_angle + (rand(n) - 0.5) * 0.09)
        passage = idx == 4
        side = (slots % 2) * 2 - 1
        y = ((slots // 2 + 0.5) / (n // 2) - 0.5) * 2.65
        for points, sign in [(starts, 1), (goals, -1)]:
            points[passage] = torch.stack(
                (sign * side * (0.86 + 0.5 * rand(n)), y + 0.1 * (rand(n) - 0.5)), -1
            )[passage]
        obstacles = starts.new_full((b, 8, 2), 5.0)
        # Three separated discs around the centre, clear of the moving path.
        centers = starts.new_tensor([[0.48, 0.34], [-0.49, 0.16], [0.39, -0.4]])
        static = (idx == 2) | (idx == 3) | (idx == 5)
        obstacles[static, :3] = (centers + (rand(3, 2) - 0.5) * 0.19)[static]
        # Split wall. Each gap between adjacent discs is narrower than an agent.
        wall = starts.new_tensor([-0.36, -0.70, -1.04, -1.46, 0.36, 0.70, 1.04, 1.46])
        obstacles[passage, :, 0] = 0
        obstacles[passage, :, 1] = (wall + 0.04 * (rand(1) - 0.5))[passage]
        self.enabled[rows] = True
        if (idx >= 6).any():
            # N1 single disc; N2/N4 head-on pairs with or without a wall.
            obstacles[idx == 6, 0] = (rand(2) - 0.5)[idx == 6] * 0.16
            pair = (idx == 7) | (idx == 9)
            self.enabled[rows, 2:] = ~pair[:, None]
            for points, sign in [(starts, 1), (goals, -1)]:
                points[pair, :2, 0] = (
                    sign * (0.95 + 0.35 * rand(2)[pair]) * starts.new_tensor([-1, 1])
                )
                points[pair, :2, 1] = ((rand(2) - 0.5) * 0.24)[pair]
            # N3 four agents with a variable opening; N4 two at the narrow gap.
            gap = (idx == 8) | (idx == 9)
            half = torch.where(idx == 9, 0.31 + 0.07 * rand(), 0.32 + 0.31 * rand())
            offset = (rand() - 0.5) * 0.24
            spacing = (1.55 - half) / 3
            line = half[:, None] + spacing[:, None] * torch.arange(4, device=device)
            obstacles[gap, :, 0] = 0
            obstacles[gap, :, 1] = (torch.cat((-line, line), 1) + offset[:, None])[gap]
            for points, sign in [(starts, 1), (goals, -1)]:
                points[idx == 8, :, 0] = (sign * side * (0.9 + 0.45 * rand(n)))[
                    idx == 8
                ]
                points[idx == 8, :, 1] = (y + 0.1 * (rand(n) - 0.5))[idx == 8]
            # N5-N8 share the moving scene. N7 loses both scans, N8 only dynamic.
            motion = idx >= 10
            obstacles[motion, :3] = (centers + (rand(3, 2) - 0.5) * 0.19)[motion]
            duration = torch.randint(5, 41, (b,), device=device)
            self.mask_length[rows] = torch.where(
                idx >= 12, duration, self.mask_length[rows]
            )
            self.event[rows] = self.mask_start[rows] + torch.where(
                idx == 13, duration // 2, 0
            )
        starts, goals = starts @ rot, goals @ rot
        if self.n_agents == 4 and (
            hasattr(self.world.agents[2], "parked_rows") or not self.enabled[rows].all()
        ):
            for i in (2, 3):
                agent = self.world.agents[i]
                if not hasattr(agent, "parked_rows"):
                    agent.parked_rows = torch.zeros_like(self.tick, dtype=torch.bool)
                    agent.parking_position = starts.new_tensor([10.0 + i * 2, 10.0])
                agent.parked_rows[rows] = ~self.enabled[rows, i]
                for pts in (starts, goals):
                    pts[~self.enabled[rows, i], i] = agent.parking_position
        if self.layout == "swarm":
            rot = torch.eye(2, device=device).expand(b, 2, 2)
            self.rotation[rows] = rot
            starts = starts.new_tensor(
                [[-1.49, -0.29], [-1.49, 0.29], [-1.0, -0.29], [-1.0, 0.29]]
            ).repeat(b, 1, 1)
            goals = starts + starts.new_tensor([2.49, 0])
            obstacles.fill_(5.0)
            obstacles[:, :4] = starts.new_tensor(
                [[-0.52, 0.49], [0.52, -0.49], [0.0, 0.94], [0.0, -0.94]]
            )
        self._place(rows, env_index, starts, goals, obstacles @ rot)
        if self.cfg.closing_cost or self.cfg.risk_discount:
            self.last_clearance[rows] = torch.minimum(
                *self.clearances(
                    starts,
                    torch.stack(
                        [o.state.pos[rows] for o in (*self.obstacles, self.blocker)], 1
                    ),
                )
            )
        self.goal_reached[rows] = ~self.enabled[rows]
        self.release_step[rows] = (~self.enabled[rows]).long() * 1000000
        if self.cfg.risk_weighted_stall:
            self.visible_risk[rows] = 0
        if self.cfg.stall_cost:
            self.distances[rows] = self.goal_distance[rows, None, :]

    def blocker_position(self):
        idx = self.layout_index
        elapsed = (self.tick - self.event).clamp_min(0)
        clock = self.tick - elapsed * (
            (idx == 11).long() + 2 * ((idx == 10) | (idx == 13)).long()
        )
        y = 0.59 * torch.sin(self.phase_offset + clock * self.dt * self.speed)
        path = torch.stack((torch.zeros_like(y), y), -1)
        pos = (path[:, None] @ self.rotation).squeeze(1)
        active = (idx == 3) | (idx == 5) | (idx >= 10)
        return pos.masked_fill(~active[:, None], 5.0)

    def observation(self, agent):
        static, dynamic = [
            (1 - sensor.measure() / self.lidar_range).clamp(0, 1)
            for sensor in agent.sensors
        ]
        blind = (
            (
                (self.layout_index == 5)
                | ((self.layout_index == 12) | (self.layout_index == 13))
            )
            & (self.tick >= self.mask_start)
            & (self.tick < self.mask_start + self.mask_length)
        )
        static = static.masked_fill((blind & (self.layout_index == 12))[:, None], 0)
        dynamic = dynamic.masked_fill((dynamic <= static) | blind[:, None], 0)
        # Cache only visible dynamic returns from the observation used for the action.
        # A static wall alone should not excuse indefinite waiting.
        if self.cfg.risk_weighted_stall:
            self.visible_risk[:, self.agent_indices[agent.name]] = dynamic.amax(-1)
        goal = self.goals[self.agent_indices[agent.name]]
        features = [agent.state.vel, goal.state.pos - agent.state.pos, static, dynamic]
        mode = self.cfg.swarm_obs
        if mode != "none":
            dp = (
                torch.stack([a.state.pos for a in self.world.agents], 1)
                - agent.state.pos[:, None]
            )
            if mode != "center":
                dv = (
                    torch.stack([a.state.vel for a in self.world.agents], 1)
                    - agent.state.vel[:, None]
                )
                state = torch.cat((dp, dv), -1)
            else:
                state = dp
            if mode == "local":
                # Exact relative state via range-limited communication. Self always included.
                mask = dp.square().sum(-1, keepdim=True) <= self.lidar_range**2
                features.append((state * mask).sum(1) / mask.sum(1))
            else:
                features.append(state.mean(1))
        return torch.cat(features, -1)

    def clearances(self, pos, obs):
        peer = (
            (torch.cdist(pos, pos) - 2 * self.agent_radius)
            .masked_fill(self.self_mask, torch.inf)
            .amin(-1)
        )
        obstacle = (
            torch.cdist(pos, obs) - self.agent_radius - self.obstacle_radii
        ).amin(-1)
        return peer, obstacle

    def process_action(self, agent):
        super().process_action(agent)
        if self.layout == "swarm":
            agent.action.u[self.goal_reached[:, self.agent_indices[agent.name]]] = 0

    def post_step(self):
        if self.layout == "swarm":
            for i, a in enumerate(self.world.agents):
                parked = self.goal_reached[:, i]
                a.state.pos[parked] = self.parked_at[parked, i]
                a.state.vel[parked] = 0
        pos = torch.stack([a.state.pos for a in self.world.agents], 1)
        goals = torch.stack([g.state.pos for g in self.goals], 1)
        obs = torch.stack([o.state.pos for o in (*self.obstacles, self.blocker)], 1)
        peer, obstacle = self.clearances(pos, obs)
        self.peer_contact = peer <= self.contact_tolerance
        self.obstacle_contact = obstacle <= self.contact_tolerance
        contact = self.peer_contact | self.obstacle_contact
        distance = (pos - goals).norm(dim=-1)
        active = ~self.goal_reached
        self.on_goal = distance < self.goal_radius
        cfg = self.cfg
        self.goal_bonus = cfg.final_reward * (active & self.on_goal)
        if cfg.safe_arrival_only:
            self.goal_bonus.masked_fill_(self.had_contact | contact, 0)
        near = (1 - torch.minimum(peer, obstacle) / cfg.safety_distance).clamp(0, 1)
        self.step_reward = (
            active
            * (cfg.progress_weight * (self.goal_distance - distance) - cfg.step_cost)
            + self.goal_bonus
            - cfg.contact_cost * contact
            - cfg.first_contact_cost * (contact & ~self.had_contact)
            - cfg.proximity_cost * near
        )
        if cfg.closing_cost or cfg.risk_discount:
            # Normalized approach to the nearest surface, zero while retreating.
            gap = torch.minimum(peer, obstacle)
            closing = ((self.last_clearance - gap) / self.dt).clamp(0, 1)
            risk = (1 - gap / 0.30).clamp(0, 1) * closing
            positive = (self.goal_distance - distance).clamp_min(
                0
            ) * cfg.progress_weight
            self.step_reward -= (
                active * risk * (cfg.closing_cost + cfg.risk_discount * positive)
            )
            self.last_clearance = gap
        if cfg.stall_cost:
            # Compare d(t-20) with d(t), including the initial distance at t=20.
            progress = self.distances[:, 0] - distance
            stalled = (self.tick[:, None] >= self.progress_window) & (
                progress < self.minimum_progress
            )
            penalty = cfg.stall_cost * (active & ~self.on_goal & stalled)
            if cfg.risk_weighted_stall:
                penalty *= 1 - self.visible_risk
            self.step_reward -= penalty
            self.distances = self.distances.roll(-1, dims=1)
            self.distances[:, -1] = distance
        if self.layout == "swarm":
            newly = active & self.on_goal
            if cfg.cohesion:
                # Keep the team together, with a margin on both spacing limits.
                span = torch.cdist(pos, pos).amax(-1)
                spread = ((span - 0.94) / 0.31).clamp(0, 1)
                crowd = ((0.09 - peer) / 0.07).clamp(0, 1)
                bad = contact | (peer < 0.02) | (span > 1.25)
                first = bad.any(1) & ~self.violated
                self.violated |= bad.any(1)
                finish = (self.goal_reached | newly).all(1) & active.any(1)
                self.step_reward -= 0.035 * spread + 0.03 * crowd
                self.step_reward -= 0.35 * first[:, None]
                self.step_reward += 1.5 * (finish & ~self.violated)[:, None]
                self.step_reward = (
                    0.75 * self.step_reward
                    + 0.25 * self.step_reward.mean(1, keepdim=True)
                )
            self.parked_at[newly] = pos[newly]
            for i, a in enumerate(self.world.agents):
                a.state.vel[newly[:, i]] = 0
        self.goal_distance = distance
        self.goal_reached |= self.on_goal
        self.had_contact |= contact

    def info(self, agent):
        return {
            **super().info(agent),
            "enabled": self.enabled[:, self.agent_indices[agent.name]].float(),
            "layout_id": self.layout_index.float(),
            "had_contact": self.had_contact[:, self.agent_indices[agent.name]].float(),
        }
