import torch
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.general_navigation import ALL_LAYOUTS, COURSE_WEIGHTS


def test_course():
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="curriculum")
    env = task.get_env_fun(140, True, 17, "cpu")()
    try:
        s = env.scenario
        for stage, w in enumerate(COURSE_WEIGHTS):
            s.set_course_progress(100 * stage, 500)
            env.reset()
            assert s.stage == stage and (torch.tensor(w)[s.layout_index] > 0).all()
        s.set_evaluation_layouts(ALL_LAYOUTS)
        td = env.reset()
        assert torch.equal(s.layout_index.bincount(), torch.full((14,), 10))
        assert (s.enabled.sum(1) == 2).sum() == 20
        for row in range(0, 140, 10):
            s.reset_world_at(row)
        td = env.reset()
        s.post_step()
        assert not s.had_contact.any()
        for t in range(6):
            td["agents", "action"] = torch.ones(140, 4, 2)
            td = env.step_mdp(env.step(td))
            assert not s.step_reward[~s.enabled].any()
            assert torch.isfinite(td["agents", "observation"]).all()
            assert (s.world.agents[2].state.pos[~s.enabled[:, 2], 0] > 10).all()
        s.tick.copy_(s.event - 1)
        before = s.blocker_position()
        s.tick += 1
        at = s.blocker_position()
        s.tick += 1
        after = s.blocker_position()
        for idx in (10, 13):
            mask = s.layout_index == idx
            torch.testing.assert_close(before[mask], after[mask])
        mask = s.layout_index == 11
        torch.testing.assert_close(at[mask], after[mask])
        s.tick.copy_(s.mask_start)
        obs = s.observation(s.world.agents[0])
        assert not obs[s.layout_index == 12, 4:].any()
        assert not obs[s.layout_index == 13, 20:].any()
        s.set_layout("open")
        s.reset_world_at(70)
        assert s.enabled[70].all() and not s.enabled[71].all()
    finally:
        env.close()


def test_inactive_loss_gradients():
    from tensordict import TensorDict
    from examples.running.run_general_navigation import mask_inactive

    active = torch.tensor([[True, True, False, False], [True] * 4])
    values = torch.arange(8.0, requires_grad=True)
    losses = TensorDict(
        {
            "loss_objective": values.view(2, 4),
            "loss_critic": values.view(2, 4, 1),
            "entropy": torch.tensor(17.0),
        },
        [],
    )
    result = mask_inactive(None, ({("agents", "course_active"): active},), losses)
    (result["loss_objective"] + result["loss_critic"]).backward()
    torch.testing.assert_close(values.grad, active.flatten().float() / 3)
    assert result["entropy"] == 17


def test_approach_rewards():
    from benchmarl.environments.vmas.general_navigation import REWARD_OVERRIDES

    for name, cost in [("T5A", 0.0), ("T5B", 0.06), ("T5C", 0.05)]:
        task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
        task.config.update(layout="open", **REWARD_OVERRIDES[name])
        env = task.get_env_fun(2, True, 17, "cpu")()
        try:
            s = env.scenario
            env.reset()
            s.reset_world_at(0)
            for a, x in zip(s.world.agents, [0.0, 0.35, -1.0, 1.0]):
                a.set_pos(torch.tensor([[x, 0.0]] * 2), None)
            s.goals[0].set_pos(torch.tensor([[0.0, 1.0]] * 2), None)
            s.last_clearance[:, 0] = torch.tensor([0.25, 0.10])
            s.goal_distance[:, 0] = 1.1
            s.post_step()
            torch.testing.assert_close(
                s.step_reward[:, 0], torch.tensor([0.098 - cost, 0.098])
            )
            s.had_contact[:, 0] = True
            s.goals[0].set_pos(torch.zeros(2, 2), None)
            s.post_step()
            assert (s.goal_bonus[:, 0] == int(name != "T5A")).all()
        finally:
            env.close()


def test_swarm_constraints_and_reset():
    from benchmarl.environments.vmas.general_navigation import REWARD_OVERRIDES

    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(layout="swarm", **REWARD_OVERRIDES["Swarm1"])
    env = task.get_env_fun(3, True, 17, "cpu")()
    try:
        s = env.scenario
        env.reset()
        s.post_step()
        assert not s.violated.any()
        a, b = s.world.agents[:2]
        a.state.pos[0] = b.state.pos[0] + torch.tensor([0.0, 0.21])
        a.state.pos[1, 1] = -1.2
        s.post_step()
        assert s.violated.tolist() == [True, True, False]
        assert not s.had_contact.any()
        s.reset_world_at(0)
        assert s.violated.tolist() == [False, True, False]
        for a, g in zip(s.world.agents, s.goals):
            a.state.pos.copy_(g.state.pos)
        s.post_step()
        assert s.done().all()
        assert s.step_reward[2].mean() > s.step_reward[1].mean()
        a.state.pos.add_(0.05)
        s.post_step()
        torch.testing.assert_close(a.state.pos, g.state.pos)
        assert not s.step_reward.any()
    finally:
        env.close()


def test_swarm_relative_features():
    for mode, width in (("center", 38), ("global", 40), ("local", 40)):
        task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
        task.config.update(layout="swarm", swarm_obs=mode)
        env = task.get_env_fun(2, True, 17, "cpu")()
        try:
            s = env.scenario
            obs = env.reset()["agents", "observation"]
            assert obs.shape == (2, 4, width)
            a = s.world.agents[0]
            for i, agent in enumerate(s.world.agents):
                agent.state.pos.copy_(
                    torch.tensor([[0.0, 0.0], [0.0, 0.0]])
                    if i == 0
                    else torch.tensor([[float(i), 0.0], [1.1, float(i)]])
                )
                agent.state.vel.fill_(i + 1.0)
            z = s.observation(a)[:, 36:]
            expected = torch.tensor([[1.5, 0.0, 1.5, 1.5], [0.825, 1.5, 1.5, 1.5]])
            if mode == "local":
                expected = torch.tensor([[0.5, 0.0, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]])
            torch.testing.assert_close(z, expected[:, : width - 36])
        finally:
            env.close()
