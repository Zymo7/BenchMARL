import pytest
import torch
from examples.running.check_pair_navigation import make_pair, scripted


def test_wall():
    env = make_pair("static")
    try:
        env.reset()
        s = env.scenario
        for obstacle in s.obstacles:
            obstacle.set_pos(torch.tensor([[4.0, 4.0]]), None)
        a, b = s.world.agents
        a.set_pos(torch.tensor([[0.0, 0.0]]), None)
        b.set_pos(torch.tensor([[0.0, 0.72]]), None)
        wall = s.obstacles[0]
        wall.set_pos(torch.tensor([[0.0, 0.35]]), None)
        obs = s.observation(a)
        assert obs.shape == (1, 36) and obs[0, 8] > 0 and not obs[0, 20:].any()
        wall.set_pos(torch.tensor([[0.0, 1.1]]), None)
        assert s.observation(a)[0, 24] > 0
        s.blocker.set_pos(torch.tensor([[0.4, 0.0]]), None)
        assert s.observation(a)[0, 20] == 0
    finally:
        env.close()


def test_history():
    env = make_pair("history", 16)
    try:
        td = env.reset()
        s = env.scenario
        assert s.motion_sign.unique().numel() == 2
        for t in range(5):
            td["agents", "action"] = torch.zeros(16, 2, 2)
            td = env.step(td)["next"]
            obs = td["agents", "observation"]
            if t == 1:
                assert obs[..., 20:].any() and obs[..., 20:].unique(dim=0).size(0) == 2
            if t >= 3:
                torch.testing.assert_close(obs, obs[:1].expand_as(obs))
                assert not obs[..., 20:].any()
    finally:
        env.close()


@pytest.mark.parametrize("layout", ["gate", "history", "blocked", "open"])
def test_pass(layout):
    result = scripted(layout, "pass")
    assert result["safe"] and result["correct_order"], result
    assert result["deadlock"] == (layout == "blocked")
    if layout == "blocked":
        assert result["recovered"]


def test_failures():
    assert scripted("blocked", "stop")["deadlock"]
    assert scripted("gate", "rush")["peer_collision"]
    assert scripted("gate", "wall")["obstacle_collision"]


@pytest.mark.parametrize(
    "fixed,adaptive", [(1.0, False), (0.95, False), (0.9, False), (1.0, True)]
)
def test_pair_han(tmp_path, fixed, adaptive):
    from benchmarl.experiment import Experiment
    from benchmarl.models.diff_han import DifferentiableHan
    from examples.running.run_ippo_pair_navigation import make_experiment

    exp = make_experiment(
        "han", "history", 128, 0, tmp_path, retention=fixed, adaptive_retention=adaptive
    )
    try:
        actor = exp.group_policies["agents"]
        net = next(m for m in actor.modules() if isinstance(m, DifferentiableHan))
        assert net.retention == fixed
        # Start with nonzero plasticity so a replay mismatch is observable.
        with torch.no_grad():
            net.layers[0].D.fill_(0.2)
        exp.collector.update_policy_weights_()
        assert sum(p.numel() for p in net.parameters()) == (1333 if adaptive else 1316)
        batch = next(iter(exp.collector))
        old = batch["agents", "log_prob"].clone()
        replay = actor.get_dist(batch.clone()).log_prob(batch["agents", "action"])
        torch.testing.assert_close(replay.reshape_as(old), old, atol=1e-4, rtol=0)
        batch = exp.algorithm.process_batch("agents", batch)
        exp.replay_buffers["agents"].extend(batch)
        exp._optimizer_loop("agents")
        for key in "ABCD":
            p = getattr(net.layers[0], key)
            assert p.isfinite().all() and p.abs().max() > 0
        if adaptive:
            for p in net.retention_gate.parameters():
                assert p.isfinite().all() and p.abs().max() > 0
        exp._save_experiment()
        checkpoint = next(exp.folder_name.glob("checkpoints/*.pt"))
        expected = actor.get_dist(batch.clone()).deterministic_sample.detach()
        x = torch.randn(2, 2, 36)
        state = {k: torch.zeros(2, 2, *shape) for k, shape in net.shapes.items()}
        reset = torch.zeros(2, 2, 1, dtype=torch.bool)
        freeze = reset.clone()
        freeze[0, 1] = True
        base = net.action_head(net.encoder(x).tanh())
        for _ in range(4):
            out, state = net.step(x, state, reset, freeze)
            torch.testing.assert_close(out, base)
        assert not state["weight0"][0, 1].any()
        assert state["weight0"][0, 0].any()
        assert not torch.equal(state["weight0"][1, 0], state["weight0"][1, 1])
        retention = torch.tensor([1.0, 0.8])[:, None, None].expand(2, 2, 1)
        window = state
        for _ in range(3):
            _, window = net.step(x, window, reset, retention=retention)
            torch.testing.assert_close(window["weight0"], state["weight0"])
        normal_out, normal = net.step(x, window, reset)
        decayed_out, decayed = net.step(x, window, reset, retention=retention)
        torch.testing.assert_close(normal_out, decayed_out)
        if adaptive:
            fixed = 0.8 + 0.2 * net.retention_gate(net.encoder(x).tanh()).sigmoid()
            assert (fixed > 0.8).all() and (fixed < 1).all() and fixed.std() > 0
        # With small, unclipped weights only the old matrix is scaled.
        torch.testing.assert_close(
            decayed["weight0"],
            normal["weight0"] - (fixed - retention).unsqueeze(-1) * state["weight0"],
            atol=1e-9,
            rtol=1e-5,
        )
        reset[1, 0] = True
        out, new = net.step(x, state, reset)
        torch.testing.assert_close(out[1, 0], base[1, 0])
        torch.testing.assert_close(out[..., 2:], base[..., 2:])
        assert not new["weight0"][1, 0].any()
        torch.testing.assert_close(new["weight0"][1, 1], state["weight0"][1, 1])
    finally:
        exp.close()
    restored = Experiment.reload_from_file(str(checkpoint))
    try:
        assert restored.model_config.adaptive_retention == adaptive
        if not adaptive:
            assert restored.model_config.retention == fixed
        actual = (
            restored.group_policies["agents"]
            .get_dist(batch.clone())
            .deterministic_sample
        )
        torch.testing.assert_close(actual, expected)
    finally:
        restored.close()


def test_paired_evaluation_and_interventions(tmp_path):
    from examples.running.evaluate_pair_navigation import evaluate, summarize
    from examples.running.run_ippo_pair_navigation import make_experiment
    from benchmarl.models.diff_han import DifferentiableHan

    exp = make_experiment("han", "history", 128, 0, tmp_path)
    try:
        policy = exp.group_policies["agents"]
        net = next(m for m in policy.modules() if isinstance(m, DifferentiableHan))
        with torch.no_grad():
            net.layers[0].D.fill_(0.1)
        count = exp.config.evaluation_episodes // 6
        # Evaluation runs six conditions side by side on the same starts.
        result = evaluate(exp, "han", "history", count, 8123, encounter=True)
        assert set(result) == {
            "han",
            "freeze0",
            "freeze4",
            "clear4",
            "freeze_peer",
            "clear_peer",
        }
        assert result["han"][0]["priority"] != result["han"][1]["priority"]
        assert result["han"][0]["goals"] == result["han"][1]["goals"]
        for rows in result.values():
            assert rows[0]["positions"][:5] == result["han"][0]["positions"][:5]
            assert rows[0]["positions"][4] == rows[1]["positions"][4]
        tracks = {key: rows[0]["positions"] for key, rows in result.items()}
        # Both agents see the cue at reset, so the first committed window ends at step four.
        for mode in ("freeze", "clear"):
            assert result[mode + "_peer"][0]["intervention_step"] == 4
            assert tracks[mode + "_peer"] == tracks[mode + "4"]
        assert tracks["han"][:9] == tracks["freeze4"][:9]
        assert tracks["han"][9] != tracks["freeze4"][9]
        assert tracks["freeze0"][:9] == tracks["clear4"][:9]
        assert tracks["han"][5] != tracks["freeze0"][5]
        assert "han_only_safe" in summarize(result)["freeze0"]
    finally:
        exp.close()


@pytest.mark.parametrize(
    "reward,expected", [("r0", -0.02), ("r1", 0), ("r2", 0), ("r3", -0.002)]
)
def test_gate_center_cost(reward, expected):
    env = make_pair("gate")
    try:
        env.reset()
        s = env.scenario
        s.pair_reward = reward
        s.world.agents[0].set_pos(torch.zeros(1, 2), None)
        s.post_step()
        s.post_step()
        assert s.step_reward[0, 0].item() == pytest.approx(expected, abs=1e-6)
    finally:
        env.close()


def test_team_credit_and_safe_bonus():
    env = make_pair("open", 2)
    try:
        env.reset()
        s = env.scenario
        s.pair_reward = "r2"
        s.goal_distance[:, 0] += 0.3
        s.post_step()
        torch.testing.assert_close(
            s.step_reward, torch.tensor([[0.225, 0.075]]).expand(2, 2)
        )
        s.had_contact[1, 0] = True
        for a, g in zip(s.world.agents, s.goals):
            a.set_pos(g.state.pos.clone(), None)
        s.goal_distance.zero_()
        s.post_step()
        torch.testing.assert_close(
            s.step_reward, torch.tensor([[4.0, 4.0], [1.0, 1.0]])
        )
        s.post_step()
        assert not s.step_reward.any()
    finally:
        env.close()


def test_stall_cost_and_reset():
    from benchmarl.environments import VmasTask

    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(
        n_agents=2, layout="blocked", lidar_mode="peer", pair_reward="r4"
    )
    env = task.get_env_fun(2, True, 0, "cpu")()
    try:
        env.reset()
        s = env.scenario
        for _ in range(15):
            s.post_step()
        before = s.step_reward.clone()
        s.post_step()
        torch.testing.assert_close(s.step_reward, before - 0.01)
        s.reset_world_at(0)
        assert s.conflict_steps.tolist() == [0, 16]
        a = s.world.agents[0]
        a.state.pos[1, 0] -= 0.08
        s.post_step()
        s.post_step()
        torch.testing.assert_close(s.step_reward[1], torch.full((2,), -0.002))
    finally:
        env.close()


def test_r5_goal_progress_only_until_first_arrival():
    from benchmarl.environments import VmasTask

    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(n_agents=2, layout="gate", lidar_mode="peer", pair_reward="r5")
    env = task.get_env_fun(5, True, 0, "cpu")()
    try:
        env.reset()
        s = env.scenario
        # Before entry, crossing the boundary, moving away, arriving, already arrived.
        old = torch.tensor([1.6, 1.1, 0.3, 0.15, 0.2])
        new = torch.tensor([1.5, 0.9, 0.4, 0.05, 0.1])
        pos = s.goals[0].state.pos.clone()
        pos[:, 0] -= new
        s.world.agents[0].set_pos(pos, None)
        s.world.agents[1].set_pos(torch.tensor([[-0.9, 0.0]]).repeat(5, 1), None)
        s.goal_distance[:, 1] = 0.4
        s.goal_distance[:, 0] = old
        s.goal_reached[-1, 0] = True
        s.post_step()
        progress = old - new
        progress[-1] = 0
        base = 0.75 * progress - 0.002 + s.goal_bonus[:, 0]
        torch.testing.assert_close(
            s.step_reward[:, 0] - base,
            torch.tensor([0.0, 0.1, -0.1, 0.1, 0.0]),
            atol=1e-6,
            rtol=0,
        )
        torch.testing.assert_close(
            s.step_reward[:, 1], 0.25 * progress - 0.002, atol=1e-6, rtol=0
        )
    finally:
        env.close()
