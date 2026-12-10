import pytest
import torch

from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models import EngramConfig, GruConfig, MlpConfig


def make_task(n_agents=2, layout="static", steps=2, **options):
    task = VmasTask.MULTI_NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(n_agents=n_agents, layout=layout, max_steps=steps)
    task.config.update(options)
    return task


def make_env(task, num_envs=2):
    return task.get_env_fun(num_envs, True, 0, "cpu")()


@pytest.mark.parametrize("n_agents", [2, 4])
@pytest.mark.parametrize(("lidar_mode", "size"), [("single", 20), ("dual", 37)])
def test_all_agents_share_one_group(n_agents, lidar_mode, size):
    env = make_env(make_task(n_agents, lidar_mode=lidar_mode))
    try:
        td = env.reset()
        assert env.group_map == {"agents": [f"agent_{i}" for i in range(n_agents)]}
        assert td["agents", "observation"].shape == (2, n_agents, size)
        assert env.action_spec["agents", "action"].shape == (2, n_agents, 2)
        assert (td["agents", "observation"][..., 4:] >= 0).all()
        assert (td["agents", "observation"][..., 4:] <= 1).all()
    finally:
        env.close()


def test_team_termination_timeout_and_partial_reset():
    env = make_env(make_task())
    try:
        initial = env.reset()
        scenario = env.scenario
        initial["agents", "action"] = torch.zeros(2, 2, 2)
        for agent, goal in zip(scenario.world.agents, scenario.goals):
            agent.set_pos(goal.state.pos[0], batch_index=0)

        step, current = env.step_and_maybe_reset(initial)
        assert step["next", "terminated"][:, 0].tolist() == [True, False]
        assert step["next", "truncated"][:, 0].tolist() == [False, False]
        assert step["next", "agents", "info", "goal_bonus"][0, :, 0].tolist() == [
            1.0,
            1.0,
        ]
        assert scenario.tick.tolist() == [0, 1]
        assert current["step_count"][:, 0].tolist() == [0, 1]

        current["agents", "action"] = torch.zeros(2, 2, 2)
        last = env.step(current)["next"]
        assert last["done"][:, 0].tolist() == [False, True]
        assert last["terminated"][:, 0].tolist() == [False, False]
        assert last["truncated"][:, 0].tolist() == [False, True]
    finally:
        env.close()


def test_first_arrival_reward_and_separate_contacts():
    env = make_env(make_task())
    try:
        env.reset()
        scenario = env.scenario
        first, second = scenario.world.agents
        first.set_pos(scenario.goals[0].state.pos[0], batch_index=0)
        scenario.post_step()
        assert scenario.goal_bonus[0, 0] == 1
        assert not scenario.done()[0]
        first.set_pos(torch.zeros(2), batch_index=0)
        scenario.post_step()
        first.set_pos(scenario.goals[0].state.pos[0], batch_index=0)
        scenario.post_step()
        assert scenario.goal_bonus[0, 0] == 0
        assert scenario.goal_reached[0, 0]

        first.set_pos(torch.zeros(2), batch_index=0)
        second.set_pos(torch.tensor([0.19, 0.0]), batch_index=0)
        first.set_pos(scenario.obstacles[0].state.pos[1], batch_index=1)
        second.set_pos(torch.tensor([-1.3, -1.3]), batch_index=1)
        scenario.post_step()
        assert scenario.peer_contact[0].tolist() == [True, True]
        assert not scenario.obstacle_contact[0].any()
        assert not scenario.peer_contact[1].any()
        assert scenario.obstacle_contact[1].tolist() == [True, False]
    finally:
        env.close()


def test_matched_occlusion_hides_different_motion_histories():
    env = make_env(
        make_task(layout="occluded", lidar_mode="dual", scenario_preset="legacy")
    )
    try:
        env.reset()
        scenario = env.scenario
        scenario.rotation[:] = torch.eye(2)
        scenario.mask_start[:] = 24
        scenario.mask_length[:] = 8
        scenario.motion_sign[:] = torch.tensor([-1.0, 1.0])
        first, second = scenario.world.agents
        first.set_pos(torch.tensor([[-0.13, 0.0], [-0.13, 0.0]]), batch_index=None)
        second.set_pos(torch.tensor([[-1.3, -1.3], [-1.3, -1.3]]), batch_index=None)
        for entity in (*scenario.goals, *scenario.obstacles):
            entity.set_pos(entity.state.pos[0].repeat(2, 1), batch_index=None)

        scenario.tick[:] = 21
        scenario.blocker.set_pos(scenario.blocker_position(), batch_index=None)
        before = scenario.observation(first)
        assert before[:, -1].tolist() == [1.0, 1.0]
        assert not torch.allclose(before[0, 20:36], before[1, 20:36])

        scenario.tick[:] = 30
        actual_position = scenario.blocker_position()
        scenario.blocker.set_pos(actual_position, batch_index=None)
        hidden = scenario.observation(first)
        torch.testing.assert_close(hidden[0], hidden[1], atol=0, rtol=0)
        assert not hidden[:, 20:].any()
        scenario.post_step()
        assert scenario.obstacle_contact[:, 0].tolist() == [True, False]

        scenario.layout_index[:] = 1
        revealed = scenario.observation(first)
        torch.testing.assert_close(revealed[:, :20], hidden[:, :20])
        torch.testing.assert_close(scenario.blocker_position(), actual_position)
        assert revealed[:, -1].tolist() == [1.0, 1.0]
    finally:
        env.close()


def test_single_scan_matches_nearest_return_and_marks_only_dropped_rays():
    single = make_env(make_task(layout="occluded", scenario_preset="legacy"))
    dual = make_env(
        make_task(layout="occluded", lidar_mode="dual", scenario_preset="legacy")
    )
    try:
        single.set_seed(29)
        single_obs = single.reset()["agents", "observation"]
        dual.set_seed(29)
        dual_obs = dual.reset()["agents", "observation"]
        torch.testing.assert_close(single_obs[..., :4], dual_obs[..., :4])
        torch.testing.assert_close(
            single_obs[..., 4:],
            torch.maximum(dual_obs[..., 4:20], dual_obs[..., 20:36]),
        )
        scenario = single.scenario
        scenario.tick[:] = scenario.mask_start
        agent = scenario.world.agents[0]
        masked = scenario.observation(agent)
        mask = scenario.mask_rays[:, 0]
        assert ((mask.sum(-1) >= 3) & (mask.sum(-1) <= 5)).all()
        torch.testing.assert_close(masked[:, 4:] == -1, mask)
        torch.testing.assert_close(masked[:, 4:][~mask], single_obs[:, 0, 4:][~mask])
        scenario.tick[:] += scenario.mask_length
        torch.testing.assert_close(scenario.observation(agent), single_obs[:, 0])
    finally:
        single.close()
        dual.close()


@pytest.mark.parametrize(
    ("goal_completion", "done"), [("individual", True), ("simultaneous", False)]
)
def test_arrival_at_different_times(goal_completion, done):
    env = make_env(make_task(goal_completion=goal_completion))
    try:
        env.reset()
        scenario = env.scenario
        earlier, later = scenario.world.agents
        start = earlier.state.pos[0].clone()
        earlier.set_pos(scenario.goals[0].state.pos[0], batch_index=0)
        scenario.post_step()
        earlier.set_pos(start, batch_index=0)
        later.set_pos(scenario.goals[1].state.pos[0], batch_index=0)
        scenario.post_step()
        assert scenario.goal_reached[0].all()
        assert scenario.on_goal[0].tolist() == [False, True]
        assert scenario.done()[0].item() == done
    finally:
        env.close()


def test_first_contact_penalty_is_charged_once_per_agent():
    env = make_env(make_task(first_contact_penalty=-0.2))
    try:
        env.reset()
        scenario = env.scenario
        first, second = scenario.world.agents
        first.set_pos(torch.tensor([0.0, 0.0]), batch_index=0)
        second.set_pos(torch.tensor([0.19, 0.0]), batch_index=0)
        distance = torch.stack(
            [
                (agent.state.pos[0] - goal.state.pos[0]).norm()
                for agent, goal in zip(scenario.world.agents, scenario.goals)
            ]
        )
        scenario.goal_distance[0] = distance
        scenario.post_step()
        with_first_contact = scenario.step_reward[0].clone()
        scenario.post_step()
        torch.testing.assert_close(
            scenario.step_reward[0] - with_first_contact, torch.full((2,), 0.2)
        )
    finally:
        env.close()


@pytest.mark.parametrize("actor_config", [EngramConfig, GruConfig])
def test_multi_agent_ippo_replay_matches_collection(actor_config, tmp_path):
    actor = actor_config.get_from_yaml()
    actor.hidden_size = 8
    if isinstance(actor, GruConfig):
        actor.replay_hidden_state = True
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = "cpu"
    cfg.on_policy_n_envs_per_worker = 2
    cfg.on_policy_collected_frames_per_batch = 24
    cfg.on_policy_minibatch_size = 12
    cfg.max_n_frames = 48
    cfg.evaluation = False
    cfg.loggers = []
    cfg.create_json = False
    cfg.save_folder = str(tmp_path)
    experiment = Experiment(
        task=make_task(4, "occluded", steps=5),
        algorithm_config=IppoConfig.get_from_yaml(),
        model_config=actor,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=0,
        config=cfg,
    )
    try:
        collector = iter(experiment.collector)
        next(collector)
        batch = next(collector)
        assert not batch["is_init"][:, 0].any()
        assert batch["is_init"][:, 1:].any()
        loss = experiment.losses["agents"]
        logp = batch[loss.tensor_keys.sample_log_prob].clone()
        with torch.no_grad():
            dist = loss.actor_network.get_dist(batch)
            torch.testing.assert_close(
                dist.log_prob(batch["agents", "action"]), logp, atol=1e-4, rtol=1e-4
            )
    finally:
        experiment.close()
