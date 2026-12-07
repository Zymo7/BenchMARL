#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#
"""Tests for the standard Engram (ENN) recurrent actor."""

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded

from benchmarl.models import EngramConfig

N_AGENTS, N_ENVS, OBS, ACT = 3, 4, 9, 2
GROUP = "agents"


def make_model(scale_factor=0.5, seed=0):
    torch.manual_seed(seed)
    cfg = EngramConfig.get_from_yaml()
    cfg.hidden_size, cfg.memory_size, cfg.scale_factor = 8, 5, scale_factor
    cfg.hebbian_lr = 0.3  # large so the trace visibly changes in a few steps
    cfg.mlp_num_cells = [16]
    in_spec = Composite(
        {GROUP: Composite({"observation": Unbounded((N_AGENTS, OBS))}, shape=(N_AGENTS,))}
    )
    out_spec = Composite(
        {GROUP: Composite({"logits": Unbounded((N_AGENTS, ACT))}, shape=(N_AGENTS,))}
    )
    return cfg.get_model(
        input_spec=in_spec,
        output_spec=out_spec,
        agent_group=GROUP,
        input_has_agent_dim=True,
        n_agents=N_AGENTS,
        centralised=False,
        share_params=True,
        device="cpu",
        action_spec=None,
    ).eval()


def step_td(model, obs, h, trace, is_init):
    td = TensorDict(
        {
            GROUP: TensorDict(
                {"observation": obs, model.h_key[1]: h, model.trace_key[1]: trace},
                batch_size=(obs.shape[0], N_AGENTS),
            ),
            "is_init": is_init,
        },
        batch_size=(obs.shape[0],),
    )
    return model(td)


def zero_state(model, b=N_ENVS):
    return (
        torch.zeros(b, N_AGENTS, model.hidden_size),
        torch.zeros(b, N_AGENTS, model.memory_size, model.hidden_size),
    )


def run_steps(model, obs_seq, init_seq):
    """Step-by-step rollout. Returns per-step input states and outputs."""
    h, tr = zero_state(model)
    hs, trs, outs = [], [], []
    for t in range(obs_seq.shape[1]):
        hs.append(h)
        trs.append(tr)
        td = step_td(model, obs_seq[:, t], h, tr, init_seq[:, t])
        outs.append(td[GROUP, "logits"])
        h, tr = td[("next", *model.h_key)], td[("next", *model.trace_key)]
    return torch.stack(hs, 1), torch.stack(trs, 1), torch.stack(outs, 1)


def replay(model, obs, init, h0=None, tr0=None):
    data = {"observation": obs}
    if h0 is not None:
        data[model.h_key[1]] = h0
        data[model.trace_key[1]] = tr0
    td = TensorDict(
        {GROUP: TensorDict(data, batch_size=(*obs.shape[:2], N_AGENTS)), "is_init": init},
        batch_size=obs.shape[:2],
    )
    return model(td)[GROUP, "logits"]


def test_memory_bank_shared_single_parameter():
    model = make_model()
    banks = [n for n, _ in model.named_parameters() if "memory_bank" in n]
    assert banks == ["cell.memory_bank"]


def test_state_isolation_across_envs_and_agents():
    model = make_model()
    torch.manual_seed(1)
    obs = torch.randn(N_ENVS, 6, N_AGENTS, OBS)
    init = torch.zeros(N_ENVS, 6, 1, dtype=torch.bool)
    init[:, 0] = True
    h_a, tr_a, _ = run_steps(model, obs, init)
    obs_b = obs.clone()
    obs_b[1, :, 2] += 5.0  # perturb only env 1, agent 2
    h_b, tr_b, _ = run_steps(model, obs_b, init)

    changed = torch.zeros(N_ENVS, N_AGENTS, dtype=torch.bool)
    changed[1, 2] = True
    # Look at the last stored input state (after 5 updates).
    assert not torch.allclose(h_a[1, -1, 2], h_b[1, -1, 2])
    assert not torch.allclose(tr_a[1, -1, 2], tr_b[1, -1, 2])
    torch.testing.assert_close(h_a[:, -1][~changed], h_b[:, -1][~changed], rtol=0, atol=0)
    torch.testing.assert_close(tr_a[:, -1][~changed], tr_b[:, -1][~changed], rtol=0, atol=0)


def test_reset_on_is_init_only_affects_that_env():
    model = make_model()
    torch.manual_seed(2)
    obs = torch.randn(N_ENVS, N_AGENTS, OBS)
    h = torch.randn(N_ENVS, N_AGENTS, model.hidden_size)
    tr = 0.05 * torch.randn(N_ENVS, N_AGENTS, model.memory_size, model.hidden_size)
    init = torch.tensor([[False], [True], [False], [True]])
    out = step_td(model, obs, h, tr, init)
    fresh = step_td(model, obs, *zero_state(model), torch.ones(N_ENVS, 1, dtype=torch.bool))
    for key in (("next", *model.h_key), ("next", *model.trace_key), (GROUP, "logits")):
        torch.testing.assert_close(out[key][[1, 3]], fresh[key][[1, 3]], rtol=0, atol=0)
        assert not torch.allclose(out[key][[0, 2]], fresh[key][[0, 2]])


@pytest.mark.parametrize("scale_factor", [0.5, 0.0])
def test_rollout_matches_segment_replay(scale_factor):
    model = make_model(scale_factor)
    torch.manual_seed(3)
    T = 20
    obs = torch.randn(N_ENVS, T, N_AGENTS, OBS)
    init = torch.rand(N_ENVS, T, 1) < 0.1
    init[:, 0] = True
    hs, trs, out_roll = run_steps(model, obs, init)

    # Full sequence replay.
    out = replay(model, obs, init, hs, trs)
    torch.testing.assert_close(out, out_roll, rtol=1e-5, atol=1e-6)

    # Segments that start mid-episode: replay from the stored memory.
    for start in (0, 7, 13):
        seg = slice(start, T)
        out_seg = replay(model, obs[:, seg], init[:, seg], hs[:, seg], trs[:, seg])
        torch.testing.assert_close(out_seg, out_roll[:, seg], rtol=1e-5, atol=1e-6)

    # Without the stored memory, a mid-episode segment would diverge
    # (only meaningful when the trace is read, i.e. alpha > 0, or h matters).
    mid_init = init[:, 7:].clone()
    if not mid_init[:, 0].all():
        out_zero = replay(model, obs[:, 7:], mid_init)
        assert not torch.allclose(out_zero, out_roll[:, 7:], atol=1e-4)


def test_alpha_zero_ignores_trace():
    model = make_model(scale_factor=0.0)
    torch.manual_seed(4)
    obs = torch.randn(N_ENVS, N_AGENTS, OBS)
    h = torch.randn(N_ENVS, N_AGENTS, model.hidden_size)
    init = torch.zeros(N_ENVS, 1, dtype=torch.bool)
    _, tr = zero_state(model)
    a = step_td(model, obs, h, tr, init)[GROUP, "logits"]
    b = step_td(model, obs, h, tr + 0.1, init)[GROUP, "logits"]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_ippo_collected_logprob_matches_replay(tmp_path):
    """End to end: actions collected step by step and the same buffer
    segments replayed through the policy give the same log-probs."""
    from benchmarl.algorithms import IppoConfig
    from benchmarl.environments import VmasTask
    from benchmarl.experiment import Experiment, ExperimentConfig
    from benchmarl.models import MlpConfig

    task = VmasTask.NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config["max_steps"] = 15  # several resets inside one batch
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = "cpu"
    cfg.max_n_frames = 320
    cfg.on_policy_collected_frames_per_batch = 160
    cfg.on_policy_n_envs_per_worker = 4
    cfg.on_policy_minibatch_size = 80
    cfg.evaluation = False
    cfg.loggers = []
    cfg.create_json = False
    cfg.checkpoint_at_end = False
    cfg.save_folder = str(tmp_path)
    actor = EngramConfig.get_from_yaml()
    algorithm = IppoConfig.get_from_yaml()
    algorithm.action_smoothness_coef = 0.01
    exp = Experiment(
        task=task,
        algorithm_config=algorithm,
        model_config=actor,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=0,
        config=cfg,
    )
    collector_iter = iter(exp.collector)
    next(collector_iter)  # first batch: episodes start at t=0
    batch = next(collector_iter)  # second batch starts mid-episode
    assert ("agents", "enn_trace_0") in batch.keys(True, True)
    assert not batch["is_init"][:, 0].all()
    loss = exp.losses["agents"]
    policy = loss.actor_network
    logp_key = loss.tensor_keys.sample_log_prob
    for start in (0, 11):
        seg = batch[:, start:].clone()
        stored = seg.get(logp_key).clone()
        with torch.no_grad():
            dist = policy.get_dist(seg)
            replayed = dist.log_prob(seg["agents", "action"])
        torch.testing.assert_close(replayed, stored, rtol=1e-4, atol=1e-4)

    train_batch = exp.algorithm.process_batch("agents", batch.clone())
    with torch.no_grad():
        action = policy.get_dist(train_batch.clone()).deterministic_sample
        valid_pairs = ~train_batch["is_init"][:, 1:, 0]
        assert valid_pairs.any() and not valid_pairs.all()
        expected = action.diff(dim=1).square().sum(-1)[valid_pairs].mean()
        regularized = loss(train_batch)
        loss.smoothness_coef = 0.0
        baseline = loss(train_batch)
    torch.testing.assert_close(regularized["action_jump_sq"], expected)
    torch.testing.assert_close(
        regularized["loss_objective"],
        baseline["loss_objective"] + algorithm.action_smoothness_coef * expected,
    )
    exp.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_navigation_timeout_flags(legacy):
    from benchmarl.environments import VmasTask

    task = VmasTask.NAVIGATION_OBS_AVOIDANCE.get_from_yaml()
    task.config.update(
        max_steps=2, n_static_obstacles=0, separate_time_limit=not legacy
    )
    env = task.get_env_fun(num_envs=2, continuous_actions=True, seed=0, device="cpu")()
    initial = env.reset()
    scenario = env.scenario
    agent = scenario.world.agents[0]
    agent.set_pos(torch.zeros(2, 2), batch_index=None)
    scenario.goal.set_pos(torch.tensor([[0.0, 0.0], [0.8, 0.0]]), batch_index=None)
    initial.set(("agents", "action"), torch.zeros(2, 1, 2))
    transition, current = env.step_and_maybe_reset(initial)
    assert transition["next", "done"][:, 0].tolist() == [True, False]
    assert transition["next", "terminated"][:, 0].tolist() == [True, False]
    if not legacy:
        torch.testing.assert_close(current["step_count"][:, 0], torch.tensor([0, 1]))

    current.set(("agents", "action"), torch.zeros(2, 1, 2))
    last = env.step(current)["next"]
    assert last["done"][1, 0]
    assert last["terminated"][1, 0].item() is legacy
    if not legacy:
        assert last["truncated"][1, 0]
    env.close()


def test_navigation_lidar_obs():
    """Lidar mode: 6 + n_rays dims, values in [0, 1], and an obstacle placed
    straight ahead on +x lights up ray 0 with the expected clearance."""
    from vmas import make_env

    env = make_env("navigation_obs_avoidance", num_envs=2, device="cpu",
                   seed=0, obs_mode="lidar", n_lidar_rays=16)
    obs = env.reset()[0]
    assert obs.shape == (2, 22)
    lidar = obs[:, 6:]
    assert lidar.min() >= 0 and lidar.max() <= 1

    scen = env.scenario
    agent = env.world.agents[0]
    agent.set_pos(torch.zeros(2, 2), batch_index=None)
    scen.obstacles[0].set_pos(torch.tensor([[0.4, 0.0]] * 2), batch_index=None)
    for o in scen.obstacles[1:]:
        o.set_pos(torch.tensor([[5.0, 5.0]] * 2), batch_index=None)
    lidar = scen.observation(agent)[:, 6:]
    # Surface clearance on ray 0 is 0.4 - 0.15 = 0.25 -> (0.6 - 0.25)/0.6.
    torch.testing.assert_close(lidar[:, 0], torch.full((2,), 0.35 / 0.6),
                               rtol=0, atol=1e-4)
    # Ray 8 points the other way and sees nothing.
    assert (lidar[:, 8] == 0).all()
