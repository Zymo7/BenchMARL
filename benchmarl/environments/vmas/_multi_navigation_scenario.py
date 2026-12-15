"""Independent goals, shared intersections and a partially observed blocker."""

import torch

from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import ANGULAR_FRICTION, DRAG, LINEAR_FRICTION
from vmas.simulator.utils import Color, ScenarioUtils

from .multi_navigation_obs_avoidance import (
    GOAL_COMPLETIONS,
    LAYOUTS,
    LIDAR_RAYS,
    OBSERVATION_SIZES,
    SCENARIO_PRESETS,
    TaskConfig,
)


class Scenario(BaseScenario):
    agent_radius = 0.10
    obstacle_radius = 0.15
    goal_radius = 0.10
    contact_tolerance = 0.005
    safety_distance = 0.30
    n_rays = LIDAR_RAYS
    dt = 0.1

    def make_world(self, batch_dim, device, **kwargs):
        defaults = TaskConfig()
        self.n_agents = kwargs.pop("n_agents", defaults.n_agents)
        self.layout = kwargs.pop("layout", defaults.layout)
        # Checkpoints written before these options reproduce the original task.
        self.lidar_mode = kwargs.pop("lidar_mode", "dual")
        self.scenario_preset = kwargs.pop("scenario_preset", "legacy")
        self.goal_completion = kwargs.pop("goal_completion", "simultaneous")
        self.first_contact_penalty = kwargs.pop("first_contact_penalty", 0.0)
        self.lidar_range = kwargs.pop("lidar_range", defaults.lidar_range)
        self.final_reward = kwargs.pop("final_reward", defaults.final_reward)
        self.agent_collision_penalty = kwargs.pop(
            "agent_collision_penalty", defaults.agent_collision_penalty
        )
        self.obstacle_collision_penalty = kwargs.pop(
            "obstacle_collision_penalty", defaults.obstacle_collision_penalty
        )
        self.obstacle_proximity_penalty = kwargs.pop(
            "obstacle_proximity_penalty", -0.01
        )
        ScenarioUtils.check_kwargs_consumed(kwargs)
        if self.n_agents not in (2, 4):
            raise ValueError("This intersection supports 2 or 4 agents.")
        if self.lidar_mode not in OBSERVATION_SIZES:
            raise ValueError(f"Unknown lidar mode {self.lidar_mode!r}.")
        if self.scenario_preset not in SCENARIO_PRESETS:
            raise ValueError(f"Unknown scenario preset {self.scenario_preset!r}.")
        if self.goal_completion not in GOAL_COMPLETIONS:
            raise ValueError(f"Unknown goal completion mode {self.goal_completion!r}.")
        self.preset = SCENARIO_PRESETS[self.scenario_preset]
        self.set_layout(self.layout)
        if not self.lidar_range > 0:
            raise ValueError("lidar_range must be positive.")

        world = World(
            batch_dim,
            device,
            x_semidim=1.65,
            y_semidim=1.65,
            substeps=5,
            dt=self.dt,
            collision_force=500,
            drag=DRAG,
            linear_friction=LINEAR_FRICTION,
            angular_friction=ANGULAR_FRICTION,
        )
        self.goals = []
        self.agent_indices = {}
        colors = (Color.BLUE, Color.ORANGE, Color.PURPLE, Color.PINK)

        def static_entity(entity):
            return entity.name.startswith("obstacle_")

        def dynamic_entity(entity):
            return isinstance(entity, Agent) or entity.name == "blocker"

        def all_obstacles(entity):
            return static_entity(entity) or dynamic_entity(entity)

        filters = (
            (all_obstacles,)
            if self.lidar_mode == "single"
            else (static_entity, dynamic_entity)
        )
        for index in range(self.n_agents):
            sensors = [
                Lidar(
                    world,
                    n_rays=self.n_rays,
                    max_range=self.lidar_range,
                    entity_filter=entity_filter,
                    render=False,
                )
                for entity_filter in filters
            ]
            agent = Agent(
                name=f"agent_{index}",
                collide=True,
                color=colors[index],
                shape=Sphere(self.agent_radius),
                dynamics=Holonomic(),
                sensors=sensors,
            )
            goal = Landmark(
                name=f"goal_{index}",
                collide=False,
                movable=False,
                color=colors[index],
                shape=Sphere(self.goal_radius),
            )
            world.add_agent(agent)
            world.add_landmark(goal)
            self.goals.append(goal)
            self.agent_indices[agent.name] = index

        self.obstacles = []
        for index in range(3):
            obstacle = Landmark(
                name=f"obstacle_{index}",
                collide=True,
                movable=False,
                color=Color.RED,
                shape=Sphere(self.obstacle_radius),
            )
            world.add_landmark(obstacle)
            self.obstacles.append(obstacle)
        # A kinematic, collidable landmark has a prescribed path and no policy.
        self.blocker = Landmark(
            name="blocker",
            collide=True,
            movable=False,
            color=Color.GRAY,
            shape=Sphere(self.preset.blocker_radius),
        )
        world.add_landmark(self.blocker)

        self.tick = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.mask_start = torch.zeros_like(self.tick)
        self.mask_length = torch.zeros_like(self.tick)
        self.layout_index = torch.zeros_like(self.tick)
        self.mask_rays = torch.zeros(
            batch_dim, self.n_agents, self.n_rays, dtype=torch.bool, device=device
        )
        self.release_step = torch.zeros(
            batch_dim, self.n_agents, dtype=torch.long, device=device
        )
        self.rotation = torch.zeros(batch_dim, 2, 2, device=device)
        self.motion_sign = torch.zeros(batch_dim, device=device)
        self.goal_distance = torch.zeros(batch_dim, self.n_agents, device=device)
        self.goal_reached = torch.zeros_like(self.goal_distance, dtype=torch.bool)
        self.on_goal = torch.zeros_like(self.goal_reached)
        self.peer_contact = torch.zeros_like(self.goal_reached)
        self.obstacle_contact = torch.zeros_like(self.goal_reached)
        self.had_contact = torch.zeros_like(self.goal_reached)
        self.goal_bonus = torch.zeros_like(self.goal_distance)
        self.step_reward = torch.zeros_like(self.goal_distance)
        self.self_mask = torch.eye(self.n_agents, dtype=torch.bool, device=device)
        self.obstacle_radii = self.goal_distance.new_tensor(
            [obstacle.shape.radius for obstacle in (*self.obstacles, self.blocker)]
        )
        return world

    def set_layout(self, layout):
        if layout not in (*LAYOUTS, "mixed"):
            raise ValueError(f"Unknown navigation layout {layout!r}.")
        self.layout = layout

    def reset_world_at(self, env_index=None):
        rows = slice(None) if env_index is None else slice(env_index, env_index + 1)
        batch = self.tick[rows].numel()
        device = self.world.device
        turns = torch.randint(4, (batch,), device=device)
        rotations = self.rotation.new_tensor(
            [[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]]
        )
        self.rotation[rows] = rotations[turns]
        sampled_layouts = torch.randint(len(LAYOUTS), (batch,), device=device)
        self.layout_index[rows] = (
            sampled_layouts if self.layout == "mixed" else LAYOUTS.index(self.layout)
        )
        earliest, latest = self.preset.mask_start_steps
        self.mask_start[rows] = torch.randint(
            earliest, latest + 1, (batch,), device=device
        )
        self.mask_length[rows] = torch.randint(4, 9, (batch,), device=device)
        self.motion_sign[rows] = 2 * torch.randint(2, (batch,), device=device) - 1
        self.release_step[rows] = torch.randint(
            self.preset.release_steps, (batch, self.n_agents), device=device
        )
        self.tick[rows] = 0

        # Opposite approaches use different depths, so a goal bay is beyond
        # the other agent's starting point. Assign directions independently of IDs.
        directions = self.rotation.new_tensor([[1, 0], [-1, 0], [0, 1], [0, -1]])
        order = torch.rand(batch, self.n_agents, device=device).argsort(dim=1)
        directions = directions[order]
        jitter = (torch.rand(batch, self.n_agents, 2, device=device) - 0.5) * 0.16
        starts = (directions * 1.14 + jitter) @ self.rotation[rows].transpose(1, 2)
        goals = (-directions * 1.40 + jitter) @ self.rotation[rows].transpose(1, 2)
        obstacles = self.rotation.new_tensor(self.preset.obstacle_centers)
        obstacles = obstacles + (torch.rand(batch, 3, 2, device=device) - 0.5) * 0.10
        obstacles = obstacles @ self.rotation[rows].transpose(1, 2)
        if self.lidar_mode == "single":
            # Pick a fixed sector near each agent's approach direction using
            # only its spawn position and RNG, independent of blocker motion.
            heading = torch.atan2(-starts[..., 1], -starts[..., 0])
            center = (heading * self.n_rays / (2 * torch.pi)).round().long()
            center += torch.randint(-1, 2, (batch, self.n_agents), device=device)
            width = torch.randint(3, 6, (batch, self.n_agents, 1), device=device)
            rays = torch.arange(self.n_rays, device=device)
            offset = (rays - center.unsqueeze(-1) + self.n_rays // 2) % self.n_rays
            offset -= self.n_rays // 2
            self.mask_rays[rows] = (offset >= -((width - 1) // 2)) & (
                offset <= width // 2
            )
        for entities, positions in (
            (self.world.agents, starts),
            (self.goals, goals),
            (self.obstacles, obstacles),
        ):
            for entity, position in zip(entities, positions.unbind(dim=1)):
                entity.set_pos(
                    position if env_index is None else position[0], env_index
                )

        blocker = self.blocker_position()[rows]
        self.blocker.set_pos(blocker if env_index is None else blocker[0], env_index)
        self.goal_distance[rows] = (starts - goals).norm(dim=-1)
        for value in (
            self.goal_reached,
            self.on_goal,
            self.peer_contact,
            self.obstacle_contact,
            self.had_contact,
            self.goal_bonus,
            self.step_reward,
        ):
            value[rows] = 0

    def blocker_position(self):
        # Both directions pass the same point at mask onset. Before and after
        # that instant, their motion histories and intersection risk differ.
        y = (
            self.preset.blocker_y_at_mask
            + (self.preset.blocker_speed * self.dt)
            * self.motion_sign
            * (self.tick - self.mask_start)
        ).clamp(-self.preset.blocker_extent, self.preset.blocker_extent)
        center = torch.stack((torch.zeros_like(y), y), dim=1)
        center = (self.rotation @ center.unsqueeze(-1)).squeeze(-1)
        return center.masked_fill((self.layout_index == 0).unsqueeze(-1), 5.0)

    def pre_step(self):
        self.tick.add_(1)
        self.blocker.set_pos(self.blocker_position(), None)

    def process_action(self, agent):
        released = self.tick >= self.release_step[:, self.agent_indices[agent.name]]
        agent.action.u = agent.action.u * released.unsqueeze(-1)

d    def post_step(self):
        pos = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        goals = torch.stack([goal.state.pos for goal in self.goals], dim=1)
        obstacles = torch.stack(
            [entity.state.pos for entity in (*self.obstacles, self.blocker)], dim=1
        )
        goal_distance = (pos - goals).norm(dim=-1)
        self.on_goal = goal_distance < self.goal_radius
        progress = self.goal_distance - goal_distance
        if self.goal_completion == "individual":
            progress = progress.masked_fill(self.goal_reached, 0)
        self.goal_bonus = self.final_reward * (self.on_goal & ~self.goal_reached)
        self.goal_reached |= self.on_goal

        peer_clearance = torch.cdist(pos, pos) - 2 * self.agent_radius
        peer_clearance = peer_clearance.masked_fill(self.self_mask, torch.inf).amin(
            dim=-1
        )
        obstacle_clearance = (
            torch.cdist(pos, obstacles) - self.agent_radius - self.obstacle_radii
        ).amin(dim=-1)
        self.peer_contact = peer_clearance <= self.contact_tolerance
        self.obstacle_contact = obstacle_clearance <= self.contact_tolerance
        contact = self.peer_contact | self.obstacle_contact
        first_contact = contact & ~self.had_contact
        self.had_contact |= contact
        nearest = torch.minimum(peer_clearance, obstacle_clearance)
        proximity = (1 - nearest / self.safety_distance).clamp(0, 1)
        self.step_reward = (
            progress
            + self.goal_bonus
            + self.agent_collision_penalty * self.peer_contact
            + self.obstacle_collision_penalty * self.obstacle_contact
            + self.first_contact_penalty * first_contact
            + self.obstacle_proximity_penalty * proximity
        )
        self.goal_distance = goal_distance

    def observation(self, agent):
        blind = (
            (self.layout_index == LAYOUTS.index("occluded"))
            & (self.tick >= self.mask_start)
            & (self.tick < self.mask_start + self.mask_length)
        ).unsqueeze(-1)
        scans = [
            (1 - sensor.measure() / self.lidar_range).clamp(0, 1)
            for sensor in agent.sensors
        ]
        goal = self.goals[self.agent_indices[agent.name]]
        prefix = (agent.state.vel, goal.state.pos - agent.state.pos)
        if self.lidar_mode == "single":
            missing = blind & self.mask_rays[:, self.agent_indices[agent.name]]
            return torch.cat((*prefix, scans[0].masked_fill(missing, -1)), dim=-1)
        static, dynamic = scans
        return torch.cat(
            (*prefix, static, dynamic.masked_fill(blind, 0), (~blind).to(static.dtype)),
            dim=-1,
        )

    def reward(self, agent):
        return self.step_reward[:, self.agent_indices[agent.name]]

    def done(self):
        completed = (
            self.goal_reached if self.goal_completion == "individual" else self.on_goal
        )
        return completed.all(dim=1)

    def info(self, agent):
        index = self.agent_indices[agent.name]
        return {
            "on_goal": self.on_goal[:, index].float(),
            "arrived": self.goal_reached[:, index].float(),
            "peer_contact": self.peer_contact[:, index].float(),
            "obstacle_contact": self.obstacle_contact[:, index].float(),
            "goal_bonus": self.goal_bonus[:, index],
        }
