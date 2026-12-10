import math

import pytest
import torch

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas._swarm_navigation_scenario import connecting_radius
from benchmarl.environments.vmas.swarm_navigation import LAYOUTS, OBSERVATION_SIZE


@pytest.fixture
def make_env():
    environments = []

    def make(layout="open", num_envs=1, **options):
        task = VmasTask.SWARM_NAVIGATION.get_from_yaml()
        task.config.update(layout=layout, **options)
        env = task.get_env_fun(num_envs, True, 24, "cpu")()
        environments.append(env)
        return env

    yield make
    for env in environments:
        env.close()


def place_team(scenario, positions, row=0):
    for position, agent in zip(positions, scenario.world.agents, strict=True):
        agent.set_pos(position, row)
        agent.set_vel(torch.zeros_like(position), row)


def zero_actions(env, current):
    current["agents", "action"] = torch.zeros_like(
        env.action_spec["agents", "action"].zero()
    )
    return current


def test_observations_include_first_lidar_hit_and_local_neighbors(make_env):
    env = make_env()
    td = env.reset()
    scenario = env.scenario
    assert env.group_map == {"agents": [f"agent_{index}" for index in range(4)]}
    assert td["agents", "observation"].shape == (1, 4, OBSERVATION_SIZE)
    assert env.action_spec["agents", "action"].shape == (1, 4, 2)
    place_team(
        scenario, torch.tensor([[0.0, 0.0], [0.50, 0.0], [0.0, 0.70], [1.1, 0.0]])
    )
    agent = scenario.world.agents[0]
    before = scenario.observation(agent)[0]
    assert before[4].item() == pytest.approx(1 - 0.40 / 1.2)
    scenario.circles[0].set_pos(torch.tensor([0.40, 0.0]), 0)
    after = scenario.observation(agent)[0]
    assert after[4].item() == pytest.approx(1 - 0.24 / 1.2)
    torch.testing.assert_close(
        after[36:].reshape(2, 5),
        torch.tensor([[0.50, 0.0, 0.0, 0.0, 1.0], [0.0, 0.70, 0.0, 0.0, 1.0]]),
    )
    scenario.world.agents[2].set_pos(torch.tensor([0.0, 1.00]), 0)
    assert not scenario.observation(agent)[0, -5:].any()


def test_curriculum_resets_and_initial_clearances(make_env):
    env = make_env("mixed", num_envs=96)
    scenario = env.scenario
    for stage, layouts in enumerate((2, 4, len(LAYOUTS))):
        scenario.set_curriculum_stage(stage)
        env.set_seed(20)
        current = env.reset()
        assert set(scenario.layout_index.tolist()) == set(range(layouts))
        widths = scenario.gap_width[scenario.gap_width > 0]
        if stage:
            assert (widths >= (0.42 if stage == 1 else 0.30)).all()
        row = env.step(zero_actions(env, current))["next"]
        assert not row["terminated"].any()
        assert (row["agents", "info", "min_clearance"] > 0).all()


def test_team_uses_connectivity_instead_of_diameter(make_env):
    env = make_env(num_envs=2)
    td = env.reset()
    scenario = env.scenario
    chain = torch.tensor([[0.0, 0.0], [0.30, 0.0], [0.60, 0.0], [0.90, 0.0]])
    split = torch.tensor([[0.0, 0.0], [0.30, 0.0], [0.98, 0.0], [1.28, 0.0]])
    for row, positions in enumerate((chain, split)):
        place_team(scenario, positions, row)
    distance = torch.cdist(chain, chain)
    assert distance.max() > scenario.config.cohesion_limit
    torch.testing.assert_close(connecting_radius(distance), torch.tensor(0.30))
    disconnected = env.step(zero_actions(env, td))["next"]
    assert disconnected["terminated"].flatten().tolist() == [False, True]
    assert disconnected["agents", "info", "disconnected"][:, 0, 0].tolist() == [
        0.0,
        1.0,
    ]


def test_goal_hold_timeout_and_partial_reset(make_env):
    env = make_env(num_envs=2, max_steps=6)
    current = env.reset()
    scenario = env.scenario
    square = torch.tensor([[-0.13, -0.13], [-0.13, 0.13], [0.13, -0.13], [0.13, 0.13]])
    place_team(scenario, scenario.goal.state.pos[0] + square)
    progress = []
    for index in range(6):
        result, current = env.step_and_maybe_reset(zero_actions(env, current))
        next_td = result["next"]
        progress.append(next_td["agents", "info", "terminal_reward"][0, 0, 0].item())
        if index < 5:
            assert not next_td["done"].any()
    assert next_td["terminated"].flatten().tolist() == [True, False]
    assert next_td["truncated"].flatten().tolist() == [False, True]
    assert progress == [0.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    assert scenario.hold_count.tolist() == [0, 0]

    place_team(
        scenario, torch.tensor([[0.0, 0.0], [0.19, 0.0], [-0.27, 0.0], [-0.54, 0.0]])
    )
    unchanged = scenario.world.agents[2].state.pos[1].clone()
    result, current = env.step_and_maybe_reset(zero_actions(env, current))
    assert result["next", "terminated"].flatten().tolist() == [True, False]
    assert scenario.tick.tolist() == [0, 1]
    assert current["step_count"].flatten().tolist() == [0, 1]
    torch.testing.assert_close(scenario.world.agents[2].state.pos[1], unchanged)


def test_substep_contact_survives_before_final_state(make_env):
    env = make_env(max_steps=1)
    current = env.reset()
    scenario = env.scenario
    place_team(
        scenario, torch.tensor([[0.0, 0.0], [0.19, 0.0], [-0.28, 0.0], [-0.56, 0.0]])
    )
    current = zero_actions(env, current)
    current["agents", "action"][0, :2, 0] = torch.tensor([-1.0, 1.0])
    next_td = env.step(current)["next"]
    final = torch.stack([agent.state.pos[0] for agent in scenario.world.agents])
    assert (
        final[1] - final[0]
    ).norm() > 2 * scenario.agent_radius + scenario.contact_tolerance
    assert next_td["agents", "info", "peer_contact"][0, 0, 0] == 1
    assert next_td["terminated"].item()
    assert not next_td["truncated"].item()
    assert (next_td["agents", "info", "terminal_reward"] == -1.5).all()


@pytest.mark.parametrize("obstacle", ["circle", "corner", "wall", "moving"])
def test_surface_contact_sources(make_env, obstacle):
    layout = {
        "circle": "circles",
        "corner": "door",
        "wall": "open",
        "moving": "moving_open",
    }[obstacle]
    env = make_env(layout)
    current = env.reset()
    s = env.scenario
    if obstacle == "circle":
        contact = s.circles[0].state.pos[0] + torch.tensor(
            [s.circle_radius + s.agent_radius, 0.0]
        )
    elif obstacle == "corner":
        corner = s.box_centers[0, 4] + s.box_half_extents[0, 4]
        contact = corner + torch.full((2,), s.agent_radius / math.sqrt(2))
    elif obstacle == "wall":
        contact = torch.tensor([2.48 - 0.09 - s.agent_radius, -0.8])
    else:
        contact = s.blocker.state.pos[0] + torch.tensor(
            [s.blocker_radius + s.agent_radius, 0.0]
        )
    s.world.agents[0].set_pos(contact, 0)
    next_td = env.step(zero_actions(env, current))["next"]
    key = "dynamic_contact" if obstacle == "moving" else "static_contact"
    assert next_td["agents", "info", key][0, 0, 0] == 1
    assert next_td["terminated"].item()


def line_positions(points, distance):
    segments = points.diff(dim=0)
    lengths = segments.norm(dim=-1)
    ends = lengths.cumsum(0)
    index = torch.searchsorted(ends, distance.contiguous()).clamp_max(len(segments) - 1)
    offset = (distance - (ends - lengths)[index]) / lengths[index]
    return points[index] + offset.unsqueeze(-1) * segments[index]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_scripted_connected_passage_and_goal_collection(make_env, layout):
    env = make_env(layout)
    s = env.scenario
    s.set_layout(layout, gap_range=(0.30, 0.30))
    current = env.reset()
    rotation = s.rotation[0].T
    gap = s.gap_offset.item()
    if layout == "circles":
        points = [[-2.19, 0.0], [-1.43, 0.63], [1.15, 0.63], [1.82, 0.0], [2.155, 0.0]]
    else:
        points = [[-2.19, 0.0], [-1.34, gap], [1.01, gap], [1.36, 0.0], [2.155, 0.0]]
    points = torch.tensor(points)
    total = points.diff(dim=0).norm(dim=-1).sum()
    chain = torch.arange(4) * 0.25
    travel = torch.arange(0, total - chain[-1], 0.047)
    travel = torch.cat((travel, (total - chain[-1]).reshape(1).expand(6)))
    local = line_positions(points, travel[:, None] + chain)
    steps = local @ rotation
    if layout.startswith("moving"):
        # Set a reproducible blocker crossing that needs a wait before moving.
        center_x = s.blocker_crossing_x.item()
        meeting = (local[:, :, 0] - center_x).abs().amin(1).argmin().item()
        s.blocker_period[:] = 8
        s.blocker_phase[:] = -2 * math.pi * meeting * s.dt / 8

        def min_separation(wait):
            offset = torch.arange(len(steps)) + wait
            trajectory = torch.stack(
                [s.blocker_position(time * s.dt)[0] for time in offset]
            )
            return (steps - trajectory[:, None]).norm(dim=-1).min().item()

        assert min_separation(0) < 0.20
        wait = next(ticks for ticks in range(1, 90) if min_separation(ticks) > 0.23)
        steps = torch.cat((steps[:1].expand(wait, -1, -1), steps))
    assert len(steps) <= 240
    for positions in steps:
        place_team(s, positions)
        current = env.step(zero_actions(env, current))["next"]
        assert not current["agents", "info", "failure"].any()
        if current["done"].item():
            break
    assert current["agents", "info", "success"].all()
