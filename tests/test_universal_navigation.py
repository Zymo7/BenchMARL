import math

import pytest
import torch
from tensordict import TensorDict

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas._universal_navigation import closest_risk
from benchmarl.models.navigation import MODELS, NavigationConfig
from examples.running.evaluate_universal_navigation import act, recovery
from examples.running.navigation_orca import project


def make_env(batch=6, **config):
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(universal=True, **config)
    return task.get_env_fun(batch, True, 17, "cpu")()


@pytest.mark.parametrize("rays", [16, 32, 64, 128])
def test_nearest_return_occlusion_and_angular_resolution(rays):
    env = make_env(rays=rays, layout="moving")
    try:
        s = env.scenario
        td = env.reset()
        assert td["agents", "observation"].shape == (6, 4, rays + 6)
        a = s.world.agents[0]
        for other in (*s.world.agents, *s.obstacles, s.blocker):
            other.set_pos(torch.full((6, 2), 3.0), None)
        a.set_pos(torch.zeros(6, 2), None)
        s.obstacles[0].set_pos(torch.tensor([[0.5, 0.0]]).expand(6, -1), None)
        s.blocker.set_pos(torch.tensor([[0.8, 0.0]]).expand(6, -1), None)
        assert s.scan(a)[0, 0] == pytest.approx(0.65, abs=1e-5)
        s.blocker.set_pos(torch.tensor([[0.3, 0.0]]).expand(6, -1), None)
        assert s.scan(a)[0, 0] == pytest.approx(0.79, abs=1e-5)
        s.obstacles[0].set_pos(torch.full((6, 2), 3.0), None)
        theta = math.pi / rays
        s.blocker.set_pos(
            0.8 * torch.tensor([[math.cos(theta), math.sin(theta)]]).expand(6, -1), None
        )
        assert bool(s.scan(a).any()) == (rays >= 32)
        s.blocker.set_pos(torch.full((6, 2), 3.0), None)
        assert not s.scan(a).any()
    finally:
        env.close()


@pytest.mark.parametrize(
    "n,density",
    [(4, False), (8, False), (16, True), (16, False), (32, False), (32, True)],
)
def test_valid_placements(n, density):
    env = make_env(12, n_agents=n, rays=16, fixed_density=density, heldout=True)
    try:
        s = env.scenario
        s.set_evaluation_layouts()
        for _ in range(3):
            env.reset()
            obstacles = torch.stack([o.state.pos for o in (*s.obstacles, s.blocker)], 1)
            for entities in (s.world.agents, s.goals):
                pos = torch.stack([a.state.pos for a in entities], 1)
                peer, obs = s.clearances(pos, obstacles)
                assert (
                    peer.min() > s.contact_tolerance and obs.min() > s.contact_tolerance
                )
                assert pos.abs().max() < s.arena_radius
    finally:
        env.close()


def test_history_delay_and_partial_reset():
    env = make_env(history=3, disturbance="delay", event_step=1, rays=16)
    try:
        td = env.reset()
        s = env.scenario
        obs = td["agents", "observation"]
        assert not obs[..., 4:6].any()
        torch.testing.assert_close(obs[..., 6:22], obs[..., 38:])
        for value in [0.2, 0.6, -0.4]:
            td["agents", "action"] = torch.full((6, 4, 2), value)
            previous = s.scans.clone()
            step = env.step(td)
            td = env.step_mdp(step)
            torch.testing.assert_close(s.scans[:, :, :-1], previous[:, :, 1:])
            torch.testing.assert_close(
                td["agents", "observation"][..., 4:6], torch.full((6, 4, 2), value)
            )
            torch.testing.assert_close(
                s.world.agents[0].action.u,
                torch.full((6, 2), 0.2 if value != 0.6 else 0.0),
            )
        before = s.scans.clone()
        s.reset_world_at(0)
        torch.testing.assert_close(before[1:], s.scans[1:])
        assert not s.commands[0].any() and s.commands[1:].any()
    finally:
        env.close()


def test_mixed_population_and_intervention():
    env = make_env(
        48,
        mix_counts=True,
        n_agents=8,
        rays=16,
        disturbance="blackout",
        event_step=1,
        duration=1,
    )
    try:
        s = env.scenario
        td = env.reset()
        assert set(s.enabled.sum(1).tolist()) == {4, 8}
        td["agents", "action"] = torch.ones(48, 8, 2)
        step = env.step(td)
        assert not step["next", "agents", "observation"][..., 6:].any()
        assert not s.step_reward[~s.enabled].any()
        assert s.goal_reached[~s.enabled].all()
        assert not s.had_contact[~s.enabled].any()
    finally:
        env.close()


def test_closest_point_risk():
    x = torch.tensor([[0.6, 0.0]]).expand(4, -1)
    v = torch.tensor([[-0.6, 0.0], [0.6, 0.0], [0.0, 0.0], [-0.1, 0.0]])
    r = closest_risk(x, v, 0.2)
    assert r[0] > 0.4 and not r[1:].any()


@pytest.mark.parametrize("kind", MODELS)
def test_actor_replay_reset_and_deployment(kind):
    torch.manual_seed(12)
    cfg = NavigationConfig(kind=kind, rays=16, width=12, history=5)
    m = cfg.actor()
    shape = (2, 9, 4)
    x = torch.randn(*shape, 86)
    td = TensorDict({}, batch_size=shape[:2])
    td["agents", "observation"] = x
    td["is_init"] = torch.zeros(2, 9, 1, dtype=torch.bool)
    td["is_init"][:, 5] = True
    state = {k: torch.randn(2, 4, *v) for k, v in m.shapes.items()}
    for k, key in m.keys_by_name.items():
        td[key] = torch.stack([state[k]] * 9, 1)
    y = m(td)["agents", "logits"]
    outputs = []
    for i, obs in enumerate(x.unbind(1)):
        out, state = m.step(obs, state, td["is_init"][:, i, None])
        outputs.append(out)
    torch.testing.assert_close(y, torch.stack(outputs, 1))
    y.square().mean().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    other = cfg.actor(16)
    other.load_state_dict(m.state_dict())
    assert all(v.shape[:2] == (2, 4) for v in state.values())


def test_adaptive_write_and_weight_only_reset():
    m = NavigationConfig(rays=16).actor()
    with torch.no_grad():
        m.layers[0].A.fill_(0.15)
        m.write_gate.bias.fill_(0.5)
    x = torch.randn(2, 4, 22)
    state = {k: torch.zeros(2, 4, *v) for k, v in m.shapes.items()}
    state["phase"].fill_(3)
    state["weight0"].fill_(0.01)
    reset = torch.zeros(2, 1, 1, dtype=torch.bool)
    out, next_state = m.step(x, state, reset)
    fixed, without = m.step(x, state, reset, write=1.0)
    torch.testing.assert_close(out, fixed)
    assert not torch.allclose(next_state["weight0"], without["weight0"])
    next_state["weight0"].sum().backward()
    assert m.write_gate.weight.grad.abs().sum() > 0
    assert m.retention_gate.weight.grad.abs().sum() > 0
    _, frozen = act(m, x, state, 4, 4, "freeze")
    torch.testing.assert_close(frozen["weight0"], state["weight0"])
    state["phase"].fill_(1)
    state["pairs0"].fill_(5.0)
    _, cleared = act(m, x, state, 4, 4, "clear")
    assert not cleared["weight0"].any()
    assert cleared["pairs0"].abs().max() > 3 and cleared["phase"].eq(2).all()


def test_recovery_and_orca_projection():
    goal = torch.tensor([[0.4, 0.0]])
    normal = torch.tensor([[[-1.0, 0.0], [0.0, 1.0]]])
    torch.testing.assert_close(
        project(goal, normal, torch.tensor([[-0.1, 0.15]])), torch.tensor([[0.1, 0.15]])
    )
    control = torch.full((2, 20), 0.02)
    trace = control.clone()
    trace[0, 2:8] = 0
    trace[1, 2:] = 0
    metrics = recovery(trace, control, 2)
    assert (
        metrics["affected"] == 2
        and metrics["recovered"] == 1
        and metrics["censored"] == 1
    )


def test_safe_budget_team_cost_only_once():
    env = make_env(layout="open", rays=16)
    try:
        s = env.scenario
        env.reset()
        s.multiplier = 2.0
        a, b, c, d = s.world.agents
        for i, agent in enumerate((a, b, c, d)):
            x = (0.0, 0.19, 0.85, -0.85)[i]
            agent.set_pos(torch.tensor([[x, 0.0]]).expand(6, 2), None)
            s.goals[i].set_pos(agent.state.pos + torch.tensor([0.0, 0.8]), None)
        s.goal_distance.fill_(0.8)
        s.post_step()
        first = s.step_reward.clone()
        s.post_step()
        torch.testing.assert_close(
            s.step_reward[:, 2:] - first[:, 2:], torch.full((6, 2), 2.0)
        )
    finally:
        env.close()


def test_minimum_equivalent_requires_matched_and_completed_runs():
    from collections import defaultdict
    from examples.running.report_universal_navigation import smallest

    def trial(**changes):
        row = defaultdict(
            lambda: None,
            model="gru",
            params=4096,
            steps=100.0,
            safe=0.90,
            collision=0.05,
            seed_ids="0 1 2",
        )
        row.update(changes)
        return row

    ref = trial()
    candidate = trial(model="adaptive", params=2048, safe=0.89, steps=104.0)
    trials = [
        ref,
        candidate,
        trial(model="adaptive", params=1000, collision=0.07),
        trial(params=1024, steps=None),
        trial(params=512, seed_ids="0"),
        trial(params=256, safe=0.85),
        trial(params=32, steps=106.0),
    ]
    assert smallest(trials, ref) == {"gru": ref, "adaptive": candidate}
    assert not smallest(trials, trial(steps=None))


def test_onset_keeps_initial_maps_and_motion_paired():
    starts = []
    for event in ("normal", "reverse", "stop", "speed"):
        env = make_env(layout="moving", disturbance=event, event_step=3, rays=16)
        try:
            torch.manual_seed(222)
            env.reset()
            s = env.scenario
            points = []
            for k in range(5):
                s.tick.fill_(k)
                points.append(s.blocker_position())
            starts.append(torch.stack(points))
        finally:
            env.close()
    for altered in starts[1:]:
        torch.testing.assert_close(altered[:4], starts[0][:4])
    torch.testing.assert_close(starts[1][4], starts[0][2])
    torch.testing.assert_close(starts[2][4], starts[0][3])
    assert not torch.equal(starts[3][4], starts[0][4])


def test_three_step_risk_matches_substeps_and_excludes_invalid_pairs():
    from benchmarl.environments.vmas._universal_navigation import three_step_risk

    # A stationary ego can accelerate into the margin, or move away.
    velocity = torch.zeros(1, 2, 2)
    command = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    offset = torch.tensor([[[[0.0, 0.0], [0.26, 0.0]]]])
    radius = torch.tensor([-torch.inf, 0.2])
    risk = three_step_risk(offset, torch.zeros_like(offset), velocity, command, radius)
    x, v = 0.0, 0.0
    for _ in range(3):
        v *= 0.75
        for _ in range(5):
            v += 0.02
            x += 0.02 * v
    assert 0 < risk[0, 0] < 1
    assert risk[0, 0].item() == pytest.approx(1 - (0.06 - x) / 0.03, abs=1e-6)
    assert risk[0, 1].item() == 0
    # A fast crossing at step two is outside the margin again by step three.
    moving = three_step_risk(
        torch.tensor([[[[0.6, 0.0]]]]), torch.tensor([[[[-3.0, 0.0]]]]),
        velocity, torch.zeros_like(command), 0.2,
    )
    assert moving.eq(1).all()


def test_three_step_penalty_changes_only_active_rewards():
    records = []
    for cost in (0.0, 0.02):
        env = make_env(batch=2, rays=32, history=3, layout="open", three_step_cost=cost)
        try:
            torch.manual_seed(319)
            td = env.reset()
            s = env.scenario
            for i, a in enumerate(s.world.agents):
                x = (0.0, 0.24, 0.8, -0.8)[i]
                a.set_pos(torch.tensor([[x, 0.0]]).repeat(2, 1), None)
                s.goals[i].set_pos(a.state.pos + torch.tensor([0.0, 0.8]), None)
            s.goal_distance.fill_(0.8)
            s.goal_reached[:, 1] = True
            s.parked_at[:, 1] = s.world.agents[1].state.pos
            action = torch.zeros(2, 4, 2)
            action[:, 0, 0] = torch.tensor([1.0, -1.0])
            td["agents", "action"] = action
            step = env.step(td)
            records.append((s.step_reward.clone(), step["next", "agents", "observation"]))
        finally:
            env.close()
    expected = torch.zeros(2, 4)
    # Three free-motion steps cover 0.006 + 0.0135 + 0.019125.
    expected[0, 0] = 0.02 * (1 - (0.04 - 0.038625) / 0.03)
    torch.testing.assert_close(records[0][0] - records[1][0], expected)
    torch.testing.assert_close(records[0][1], records[1][1])
