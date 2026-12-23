import pytest
import torch

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.general_navigation import LAYOUTS


def make_env(n=4, count=12):
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(n_agents=n)
    return task.get_env_fun(count, True, 17, "cpu")()


@pytest.mark.parametrize("n", [4, 8, 16])
def test_layouts_and_clearance(n):
    env = make_env(n, 48)
    try:
        s = env.scenario
        s.set_evaluation_layouts()
        for _ in range(4):
            td = env.reset()
            assert td["agents", "observation"].shape == (48, n, 36)
            assert s.layout_index.bincount().tolist() == [8] * 6
            assert (s.goal_distance > s.goal_radius).all()
            obs = torch.stack([o.state.pos for o in (*s.obstacles, s.blocker)], 1)
            for entities in [s.world.agents, s.goals]:
                pos = torch.stack([a.state.pos for a in entities], 1)
                assert (
                    torch.cdist(pos, pos).masked_fill(s.self_mask, torch.inf).min()
                    > 0.205
                )
                assert (torch.cdist(pos, obs) - s.obstacle_radii).min() > 0.105
        s.post_step()
        assert not s.had_contact.any()
        td["agents", "action"] = torch.zeros(48, n, 2)
        assert torch.isfinite(env.step(td)["next", "agents", "reward"]).all()
    finally:
        env.close()


def test_same_reward_and_contact_history():
    env = make_env()
    try:
        s = env.scenario
        s.set_evaluation_layouts()
        env.reset()
        for j, o in enumerate((*s.obstacles, s.blocker)):
            o.set_pos(torch.full((12, 2), 5.0 + j), None)
        for i, (a, g) in enumerate(zip(s.world.agents, s.goals)):
            pos = torch.tensor([[-1.0 + 0.6 * i, 0.0]]).repeat(12, 1)
            a.set_pos(pos, None)
            g.set_pos(pos + torch.tensor([0.0, 1.0]), None)
        s.goal_distance.fill_(1.1)
        s.post_step()
        torch.testing.assert_close(s.step_reward, torch.full_like(s.step_reward, 0.098))
        a, b = s.world.agents[:2]
        b.set_pos(a.state.pos + torch.tensor([0.19, 0.0]), None)
        s.post_step()
        torch.testing.assert_close(s.step_reward[:, 0], torch.full((12,), -0.617))
        s.post_step()
        torch.testing.assert_close(s.step_reward[:, 0], torch.full((12,), -0.117))
        a.set_pos(s.goals[0].state.pos.clone(), None)
        s.post_step()
        assert s.goal_bonus[:, 0].eq(1).all()
        s.post_step()
        assert s.step_reward[:, 0].eq(0).all()
        s.reset_world_at(1)
        assert not s.had_contact[1].any() and s.had_contact[0, 0]
        assert not s.goal_reached[1].any() and s.goal_reached[0, 0]
    finally:
        env.close()


def test_dynamic_blackout_and_motion():
    env = make_env()
    try:
        s = env.scenario
        s.set_layout("occluded")
        env.reset()
        old = s.blocker.state.pos.clone()
        s.pre_step()
        assert not torch.equal(old, s.blocker.state.pos)
        a, b = s.world.agents[:2]
        b.set_pos(a.state.pos + torch.tensor([0.25, 0.0]), None)
        s.tick.copy_(s.mask_start - 1)
        before = s.observation(a)
        assert before[:, 20:].any()
        s.tick.copy_(s.mask_start)
        masked = s.observation(a)
        assert not masked[:, 20:].any()
        torch.testing.assert_close(before[:, :20], masked[:, :20])
        s.tick += s.mask_length
        torch.testing.assert_close(s.observation(a), before)
        for layout in LAYOUTS:
            s.set_layout(layout)
            env.reset()
            assert (s.layout_index == LAYOUTS.index(layout)).all()
    finally:
        env.close()


@pytest.mark.parametrize("variant", ["G0", "G1", "G2", "G3", "G4"])
def test_isolated_reward_variants(variant):
    from benchmarl.environments.vmas.general_navigation import REWARD_OVERRIDES

    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="open", **REWARD_OVERRIDES[variant])
    env = task.get_env_fun(2, True, 17, "cpu")()
    try:
        s = env.scenario
        env.reset()
        for i, (agent, goal) in enumerate(zip(s.world.agents, s.goals)):
            pos = torch.tensor([[-1.0 + 0.6 * i, 0.0]]).repeat(2, 1)
            agent.set_pos(pos, None)
            goal.set_pos(pos + torch.tensor([0.0, 1.0]), None)
        a, b = s.world.agents[:2]
        s.goal_distance.fill_(1.0)
        if variant == "G4":
            # The fixture moved every start after reset. Align its original distance history too.
            s.distances.fill_(1.0)
        b.set_pos(a.state.pos + torch.tensor([0.425, 0.0]), None)
        for t in range(1, 21):
            s.tick.fill_(t)
            s.post_step()
            cost = (
                0.002
                + (0.00375 if variant == "G3" else 0)
                + (0.01 if t == 20 and variant == "G4" else 0)
            )
            assert s.step_reward[0, 0].item() == pytest.approx(-cost, abs=1e-6)
        if variant == "G4":
            s.reset_world_at(1)
            assert s.tick.tolist() == [20, 0]
            torch.testing.assert_close(s.distances[1], s.goal_distance[1].expand(20, 4))
            assert s.distances[0, :, 0].eq(1.0).all()
        b.set_pos(a.state.pos[0] + torch.tensor([0.19, 0.0]), 0)
        s.post_step()
        first = s.step_reward[0, 0].item()
        s.post_step()
        assert s.step_reward[0, 0].item() - first == pytest.approx(
            1.5 if variant == "G1" else 0.5
        )
        a.set_pos(s.goals[0].state.pos.clone(), None)
        s.post_step()
        assert s.goal_bonus[0, 0].item() == (0 if variant == "G2" else 1)
        assert s.goal_bonus[1, 0].item() == 1
        s.post_step()
        assert not s.goal_bonus[:, 0].any()
        assert s.step_reward[0, 0].item() == 0
    finally:
        env.close()


def test_g2_rejects_same_step_contact():
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="open", safe_arrival_only=True)
    env = task.get_env_fun(1, True, 17, "cpu")()
    try:
        env.reset()
        s = env.scenario
        for a in s.world.agents[:2]:
            a.set_pos(s.goals[0].state.pos.clone(), None)
        s.post_step()
        assert s.goal_reached[0, 0] and s.peer_contact[0, 0] and not s.goal_bonus[0, 0]
    finally:
        env.close()


def test_stall_cost_after_real_reset():
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="open", stall_cost=0.01)
    env = task.get_env_fun(8, True, 11, "cpu")()
    try:
        td = env.reset()
        for t in range(1, 23):
            td["agents", "action"] = torch.zeros(8, 4, 2)
            step = env.step(td)
            expected = -0.002 if t < 20 else -0.012
            torch.testing.assert_close(
                step["next", "agents", "reward"], torch.full((8, 4, 1), expected)
            )
            td = env.step_mdp(step)
    finally:
        env.close()


@pytest.mark.parametrize(
    "name,first,stall",
    [("G5", 1.5, 0.01), ("G6", 1.5, 0.005), ("G7", 1.0, 0.005), ("G8", 1.5, 0.005)],
)
def test_combination_costs_and_visible_risk(name, first, stall):
    from benchmarl.environments.vmas.general_navigation import REWARD_OVERRIDES

    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="open", **REWARD_OVERRIDES[name])
    env = task.get_env_fun(2, True, 17, "cpu")()
    try:
        env.reset()
        s = env.scenario
        assert s.cfg.first_contact_cost == first
        assert s.cfg.risk_weighted_stall == (name == "G8")
        for i, a in enumerate(s.world.agents):
            a.set_pos(
                torch.tensor([[0.0, 0.0], [0.5, 0.0], [-1.3, 0.0], [0.0, 1.3]])[
                    i
                ].repeat(2, 1),
                None,
            )
        dist = torch.stack(
            [
                (a.state.pos - g.state.pos).norm(dim=-1)
                for a, g in zip(s.world.agents, s.goals)
            ],
            1,
        )
        s.goal_distance.copy_(dist)
        s.distances[:] = dist[:, None]
        s.tick.fill_(20)
        s.layout_index[1] = 5
        s.mask_start[1] = 20
        s.mask_length[1] = 8
        obs = s.observation(s.world.agents[0])
        assert obs[0, 20:].max() > 0 and not obs[1, 20:].any()
        s.post_step()
        weight = 1 - obs[:, 20:].amax(-1) if name == "G8" else torch.ones(2)
        torch.testing.assert_close(s.step_reward[:, 0], -0.002 - stall * weight)
        if name == "G8":
            s.reset_world_at(0)
            assert not s.visible_risk[0].any()
    finally:
        env.close()
