"""Opt-in independent-goal benchmark. Sensor history advances once per physics step."""

import math

import torch

from ._general_navigation import Scenario as General
from .general_navigation import ALL_LAYOUTS, LAYOUTS

EVENTS = (
    "normal",
    "gain",
    "wind",
    "drag",
    "delay",
    "reverse",
    "stop",
    "speed",
    "blackout",
)
LIMITED_EVENTS = ("wind_off", "gain_off")


def study_events(layouts, draw):
    """Uniform layouts, nominal 50%, four interventions at 12.5% each."""
    moving = (layouts == 3) | (layouts == 5)
    result = torch.zeros_like(layouts)
    for i, name in enumerate(("wind", "gain", "blackout")):
        result[draw == i] = EVENTS.index(name)
    result[moving & (draw >= 3) & (draw < 6)] = EVENTS.index("reverse")
    return result


def closest_risk(offset, relative_velocity, radius, horizon=1.0, margin=0.15):
    """Risk for pairs closing within the lookahead, based on predicted clearance."""
    dot = (offset * relative_velocity).sum(-1)
    t = (-dot / relative_velocity.square().sum(-1).clamp_min(1e-8)).clamp(0, horizon)
    gap = (offset + t.unsqueeze(-1) * relative_velocity).norm(dim=-1) - radius
    return (dot < 0) * (1 - gap / margin).clamp(0, 1) * (1 - t / (2 * horizon))


def three_step_risk(offset, other_velocity, velocity, command, radius, margin=0.03):
    """Minimum predicted clearance over the next three actions, per agent.

    offset and other_velocity index (batch, agent, object, xy), with broadcasting.
    Only the controlled agent holds its command. Other objects coast at their
    last observed velocity. Mask self and unused slots with negative infinite radii.
    """
    displacement = torch.zeros_like(velocity)
    min_gap = None
    for step in range(1, 4):
        # VMAS applies drag once, then integrates five 0.02 s substeps at unit mass.
        velocity = 0.75 * velocity
        displacement = displacement + 0.1 * velocity + 0.006 * command
        velocity = velocity + 0.1 * command
        relative = offset + (0.1 * step) * other_velocity - displacement.unsqueeze(-2)
        gap = (relative.norm(dim=-1) - radius).amin(-1)
        min_gap = gap if min_gap is None else torch.minimum(min_gap, gap)
    return (1 - min_gap / margin).clamp(0, 1)


class Scenario(General):
    supported_counts = (4, 8, 16, 32)

    def make_world(self, batch_dim, device, **kwargs):
        kwargs.pop("universal", None)
        self.n_rays = kwargs.pop("rays", 64)
        self.history = kwargs.pop("history", 1)
        self.mix_counts = kwargs.pop("mix_counts", False)
        self.event_name = kwargs.pop("disturbance", "normal")
        self.event_step = kwargs.pop("event_step", 24)
        self.duration = kwargs.pop("duration", 12)
        self.heldout = kwargs.pop("heldout", False)
        self.hard_fraction = kwargs.pop("hard_fraction", 0.0)
        self.risk_cost = kwargs.pop("risk_cost", 0.0)
        self.three_step_cost = kwargs.pop("three_step_cost", 0.0)
        self.multiplier = 0.0
        n = kwargs.get("n_agents", 4)
        density = kwargs.pop("fixed_density", False)
        self.scale = math.sqrt(n / 4) if density else 1.0
        self.arena_radius = 1.65 * self.scale
        # Continue the split wall to the new arena edge.
        self.obstacle_count = 8 + 2 * math.ceil((self.arena_radius - 1.65) / 0.36)
        if (
            self.n_rays not in (16, 32, 64, 128)
            or self.history not in (1, 3, 5)
            or self.event_name not in (*EVENTS, *LIMITED_EVENTS, "random", "study")
            or self.event_step < 1
            or self.duration < 1
            or self.risk_cost < 0
            or not math.isfinite(self.three_step_cost)
            or self.three_step_cost < 0
            or not 0 <= self.hard_fraction <= 1
            or self.mix_counts
            and (n != 8 or density)
            or kwargs.get("swarm_obs", "none") != "none"
            or kwargs.get("cohesion", False)
        ):
            raise ValueError("Invalid universal navigation configuration")
        # Always construct the general geometry, even for the open test layout.
        layout = kwargs.pop("layout", "mixed")
        if layout not in (*LAYOUTS, "mixed", "swarm") or layout == "swarm" and n != 4:
            raise ValueError("Unsupported layout or agent count")
        world = super().make_world(batch_dim, device, layout="mixed", **kwargs)
        self.set_layout(layout)
        self.commands = self.goal_distance.new_zeros(batch_dim, n, 2, 2)
        self.scans = self.goal_distance.new_zeros(
            batch_dim, n, self.history, self.n_rays
        )
        self.blocker_velocity = self.goal_distance.new_zeros(batch_dim, 2)
        self.kind = torch.zeros_like(self.tick)
        self.wind = self.blocker_velocity.clone()
        self.onset = self.tick.clone()
        for i, a in enumerate(world.agents):
            a.parked_rows = torch.zeros_like(self.tick, dtype=torch.bool)
            a.parking_position = self.goal_distance.new_tensor([15.0 + i * 2, 15.0])
        return world

    def reset_world_at(self, env_index=None):
        rows = slice(None) if env_index is None else slice(env_index, env_index + 1)
        # Generate the same random variates for all event arms, including controls.
        b = len(self.tick[rows])
        device = self.tick.device
        kind = torch.randint(len(EVENTS), (b,), device=device)
        onset = torch.randint(12, 41, (b,), device=device)
        mode = self.event_name.removesuffix("_off")
        self.kind[rows] = (
            kind
            if mode == "random"
            else EVENTS.index("normal" if mode == "study" else mode)
        )
        self.onset[rows] = onset if mode in ("random", "study") else self.event_step
        wind = torch.rand(b, device=device) * 2 * torch.pi
        self.wind[rows] = torch.stack((wind.cos(), wind.sin()), -1) * 0.28
        self.commands[rows] = 0
        self.blocker_velocity[rows] = 0
        super().reset_world_at(env_index)
        if mode == "study":
            self.kind[rows] = study_events(
                self.layout_index[rows], torch.randint(8, (b,), device=device)
            )
        for i, agent in enumerate(self.world.agents):
            self.scans[rows, i] = self.scan(agent)[rows, None, :]

    def _place(self, rows, env_index, starts, goals, obstacles):
        idx = self.layout_index[rows]
        b, n = starts.shape[:2]
        device = idx.device
        if self.layout == "mixed" and self.fixed_layouts is None and self.hard_fraction:
            hard = torch.rand(b, device=device) < self.hard_fraction
            idx[hard] = torch.randint(3, 6, (b,), device=device)[hard]
        count = torch.full_like(idx, n)
        if self.mix_counts:
            count[torch.rand(b, device=device) < 0.5] = 4
        self.enabled[rows] = torch.arange(n, device=device) < count[:, None]
        if self.layout != "swarm":
            # Evenly spaced slots prevent initial overlap at high densities.
            slots = (
                torch.rand(b, n, device=device)
                .masked_fill(~self.enabled[rows], 2.0)
                .argsort(1)
                .argsort(1)
            )
            phase = torch.rand(b, 1, device=device) * 2 * torch.pi
            angle = slots * 2 * torch.pi / count[:, None] + phase
            shift = 1 + (torch.rand(b, 1, device=device) * (count[:, None] - 1)).long()
            delta = torch.where(
                idx[:, None] == 0, shift * 2 * torch.pi / count[:, None], torch.pi
            )

            def ring(theta):
                r = (1.28 + 0.18 * torch.rand(b, n, 1, device=device)) * self.scale
                return r * torch.stack((theta.cos(), theta.sin()), -1)

            starts, goals = ring(angle), ring(angle + delta)
            obstacles = starts.new_full((b, self.obstacle_count, 2), 9.0)
            static = (idx == 2) | (idx == 3) | (idx == 5)
            # Hold out a different obstacle arrangement, not just different seeds.
            centers = (
                [[0.42, 0.56], [-0.46, -0.34], [0.49, -0.48], [-0.53, 0.39]]
                if self.heldout
                else [[0.48, 0.34], [-0.49, 0.16], [0.39, -0.4]]
            )
            jitter = (torch.rand(b, len(centers), 2, device=device) - 0.5) * 0.15
            obstacles[static, : len(centers)] = (starts.new_tensor(centers) + jitter)[
                static
            ]
            passage = idx == 4
            half = self.obstacle_count // 2
            gap = (0.29 if self.heldout else 0.35) + 0.05 * torch.rand(
                b, 1, device=device
            )
            wall = gap + (self.arena_radius - 0.15 - gap) * torch.linspace(
                0, 1, half, device=device
            )
            obstacles[passage, :, 0] = 0
            obstacles[passage, :, 1] = torch.cat((wall, -wall), 1)[passage]
            # Two columns per side for 32 agents in the fixed area.
            columns = 2 if n == 32 else 1
            side = (slots % 2) * 2 - 1
            x = side * (
                1.0
                + 0.33 * ((slots // 2) % columns)
                + 0.1 * torch.rand(b, n, device=device)
            )
            y = (
                (slots // (2 * columns) + 0.5) / (count[:, None] / (2 * columns)) - 0.5
            ) * 2.75
            for points, sign in [(starts, 1), (goals, -1)]:
                points[passage] = torch.stack((sign * x, y), -1)[passage] * self.scale
            rotation = self.rotation[rows]
            starts, goals, obstacles = (
                starts @ rotation,
                goals @ rotation,
                obstacles @ rotation,
            )
        for i, agent in enumerate(self.world.agents):
            parked = ~self.enabled[rows, i]
            agent.parked_rows[rows] = parked
            starts[parked, i] = goals[parked, i] = agent.parking_position
        super()._place(rows, env_index, starts, goals, obstacles)

    def blocker_position(self, tick=None):
        """Evaluate the scripted path at an integer or fractional control tick."""
        if tick is None:
            tick = self.tick
        elapsed = (tick - self.onset).clamp_min(0)
        rate = (
            (self.kind == EVENTS.index("stop")).float()
            + 2 * (self.kind == EVENTS.index("reverse")).float()
            - 0.75 * (self.kind == EVENTS.index("speed")).float()
        )
        clock = tick - elapsed * rate
        y = 0.59 * torch.sin(self.phase_offset + clock * self.dt * self.speed)
        pos = (
            torch.stack((torch.zeros_like(y), y), -1)[:, None] @ self.rotation
        ).squeeze(1)
        return pos.masked_fill(
            ~(
                (self.layout_index == 3)
                | (self.layout_index == 5)
                | (self.layout_index == len(ALL_LAYOUTS))
            )[:, None],
            9.0,
        )

    def pre_step(self):
        # process_action has set each applied force. Predict before moving the
        # blocker or advancing the physics, with no access to future positions.
        if self.three_step_cost:
            agents = self.world.agents
            pos = torch.stack([a.state.pos for a in agents], 1)
            vel = torch.stack([a.state.vel for a in agents], 1)
            command = torch.stack([a.action.u for a in agents], 1)
            obs = torch.stack([o.state.pos for o in (*self.obstacles, self.blocker)], 1)
            motion = torch.zeros_like(obs)
            motion[:, -1] = self.blocker_velocity
            radius = (
                torch.cat(
                    (
                        pos.new_full((self.n_agents,), self.agent_radius),
                        self.obstacle_radii,
                    )
                )
                + self.agent_radius
            )
            radius = radius.expand(len(pos), self.n_agents, -1).clone()
            radius[:, :, : self.n_agents].masked_fill_(
                self.self_mask | ~self.enabled[:, None, :], -torch.inf
            )
            self.action_risk = three_step_risk(
                torch.cat((pos, obs), 1)[:, None] - pos[:, :, None],
                torch.cat((vel, motion), 1)[:, None],
                vel,
                command,
                radius,
            )
        old = self.blocker.state.pos.clone()
        super().pre_step()
        self.blocker_velocity = (self.blocker.state.pos - old) / self.dt

    def process_action(self, agent):
        i = self.agent_indices[agent.name]
        u = agent.action.u
        history = self.commands[:, i]
        changed = self.tick >= self.onset
        if self.event_name in LIMITED_EVENTS:
            changed &= self.tick < self.onset + self.duration
        mode = (self.kind * changed)[:, None]
        applied = torch.where(mode == EVENTS.index("delay"), history[:, 0], u)
        applied = torch.where(mode == EVENTS.index("gain"), 0.6 * applied, applied)
        applied = (
            applied
            + (mode == EVENTS.index("wind")) * self.wind
            - (mode == EVENTS.index("drag")) * agent.state.vel * 0.55
        )
        history[:, 0] = history[:, 1]
        history[:, 1] = u
        agent.action.u = applied.masked_fill(self.goal_reached[:, i, None], 0)

    def info(self, agent):
        info = super().info(agent)
        if self.event_name == "study":
            # Log assignments on termination only. Never part of actor inputs.
            info["assigned_event"] = self.kind.float()
            info["event_started"] = (self.tick > self.onset).float()
        return info

    def scan(self, agent):
        static, dynamic = [
            (1 - s.measure() / self.lidar_range).clamp(0, 1) for s in agent.sensors
        ]
        blind = (
            (self.layout_index == 5)
            & (self.tick >= self.mask_start)
            & (self.tick < self.mask_start + self.mask_length)
        )
        lost = (
            (self.kind == EVENTS.index("blackout"))
            & (self.tick >= self.onset)
            & (self.tick < self.onset + self.duration)
        )
        return torch.maximum(
            static, dynamic.masked_fill(blind[:, None], 0)
        ).masked_fill(lost[:, None], 0)

    def observation(self, agent):
        i = self.agent_indices[agent.name]
        return torch.cat(
            (
                agent.state.vel,
                self.goals[i].state.pos - agent.state.pos,
                self.commands[:, i, 1],
                self.scans[:, i].flatten(1),
            ),
            -1,
        )

    def post_step(self):
        active = ~self.goal_reached
        old_contact = self.had_contact.clone()
        # The old swarm layout already parks arrivals.
        if self.layout != "swarm":
            for i, a in enumerate(self.world.agents):
                parked = ~active[:, i] & self.enabled[:, i]
                a.state.pos[parked] = self.parked_at[parked, i]
                a.state.vel[parked] = 0
        super().post_step()
        pos = torch.stack([a.state.pos for a in self.world.agents], 1)
        newly = active & self.goal_reached
        self.parked_at[newly] = pos[newly]
        for i, a in enumerate(self.world.agents):
            a.state.vel[newly[:, i]] = 0
            if self.history > 1:
                self.scans[:, i, :-1] = self.scans[:, i, 1:].clone()
            self.scans[:, i, -1] = self.scan(a)
        if self.risk_cost:
            vel = torch.stack([a.state.vel for a in self.world.agents], 1)
            obs = torch.stack([o.state.pos for o in (*self.obstacles, self.blocker)], 1)
            other_vel = torch.zeros_like(obs)
            other_vel[:, -1] = self.blocker_velocity
            radius = torch.cat(
                (pos.new_full((self.n_agents,), self.agent_radius), self.obstacle_radii)
            )
            risk = closest_risk(
                torch.cat((pos, obs), 1)[:, None] - pos[:, :, None],
                torch.cat((vel, other_vel), 1)[:, None] - vel[:, :, None],
                radius + self.agent_radius,
            )
            self.step_reward -= self.risk_cost * active * risk.amax(-1)
        if self.three_step_cost:
            self.step_reward -= self.three_step_cost * active * self.action_risk
        # One team-level event matches the episode constraint used by the dual update.
        first_team_contact = self.had_contact.any(1) & ~old_contact.any(1)
        self.step_reward -= self.multiplier * first_team_contact[:, None]
        self.step_reward.masked_fill_(~self.enabled, 0.0)
