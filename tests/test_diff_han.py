import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded

from benchmarl.models import DifferentiableHanConfig
from benchmarl.models.han import HanLayer


def model(d_scale):
    torch.manual_seed(17)
    cfg = DifferentiableHanConfig.get_from_yaml()
    cfg.d_scale = d_scale

    def spec(name, n):
        return Composite({"agents": Composite({name: Unbounded((1, n))}, shape=(1,))})

    return cfg.get_model(
        spec("observation", 9),
        spec("logits", 4),
        "agents",
        True,
        1,
        False,
        True,
        "cpu",
        None,
    )


def initial(net, batch, dtype=torch.float):
    return {k: torch.zeros(batch, 1, *s, dtype=dtype) for k, s in net.shapes.items()}


@pytest.mark.parametrize("d_scale", [0, 1])
def test_han_forward_parity(d_scale):
    net = model(d_scale)
    refs = []
    for layer in net.layers:
        ref = HanLayer(*layer.initial.shape, d_scale=d_scale)
        ref.W.copy_(layer.initial)
        for name in "ABCD":
            param = getattr(layer, name)
            if param is not None:
                with torch.no_grad():
                    param.uniform_(-0.4, 0.4)
                getattr(ref, name).copy_(param.detach())
        refs.append(ref)
    state = initial(net, 1)
    for t in range(12):
        x = torch.randn(1, 1, 9)
        logits, state = net.step(x, state, torch.full((1, 1, 1), t == 0))
        expected = refs[1](refs[0](x).tanh())
        torch.testing.assert_close(logits, expected)
        for i, ref in enumerate(refs):
            if (t + 1) % 4 == 0:
                ref.update_weights()
            torch.testing.assert_close(state[f"weight{i}"][0, 0], ref.W)


@pytest.mark.parametrize("d_scale", [0, 1])
def test_delayed_credit_and_finite_difference(d_scale):
    net = model(d_scale).double()
    xs = torch.randn(5, 1, 1, 9, dtype=torch.double)

    def loss():
        state = initial(net, 1, torch.double)
        for t, x in enumerate(xs):
            logits, state = net.step(x, state, torch.full((1, 1, 1), t == 0))
            if t < 4:
                assert not logits.requires_grad
        return logits.sum()

    loss().backward()
    for p in net.parameters():
        assert p.grad.isfinite().all() and p.grad.abs().max() > 0
        direction = torch.randn_like(p)
        with torch.no_grad():
            p.add_(direction, alpha=1e-6)
            plus = loss()
            p.add_(direction, alpha=-2e-6)
            minus = loss()
            p.add_(direction, alpha=1e-6)
        torch.testing.assert_close((plus - minus) / 2e-6, (p.grad * direction).sum())


def test_replay_isolation_and_partial_window():
    net = model(1)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.1, 0.1)
    x = torch.randn(3, 13, 1, 9)
    reset = torch.zeros(3, 13, 1, dtype=torch.bool)
    reset[:, 0] = True
    reset[1, 6] = True
    state = initial(net, 3)
    snapshots = []
    expected = []
    for t in range(13):
        td = TensorDict({}, [3])
        td["agents", "observation"] = x[:, t]
        td["is_init"] = reset[:, t]
        for name, key in net.keys_by_name.items():
            td[key] = state[name]
        snapshots.append(td.clone())
        out = net(td)
        expected.append(out[net.out_key])
        state = {k: out[("next", *key)] for k, key in net.keys_by_name.items()}
    batch = torch.stack(snapshots, dim=1)
    expected = torch.stack(expected, dim=1)
    for start in (0, 3, 6):
        for env in range(3):
            out = net(batch[env : env + 1, start:].clone())[net.out_key]
            torch.testing.assert_close(out, expected[env : env + 1, start:])


@pytest.mark.parametrize("mode,base_mode", [("nearest", "legacy"), ("lidar", "residual")])
def test_ippo_real_collector_replay_and_checkpoint(tmp_path, mode, base_mode):
    from examples.running import run_ippo_enn_navigation_obs_avoidance as nav
    from benchmarl.experiment import Experiment

    args = nav.build_parser().parse_args(
        [
            "--actor",
            "diff_han",
            "--obs-mode", mode,
            "--han-base-mode", base_mode,
            "--han-d-scale",
            "1",
            "--frames-per-batch",
            "64",
            "--minibatch-size",
            "32",
            "--n-envs",
            "4",
            "--minibatch-iters",
            "2",
            "--max-n-frames",
            "64",
            "--checkpoint-interval",
            "0",
            "--evaluation-interval",
            "64",
            "--no-final-videos",
            "--no-evaluation",
            "--loggers",
            "--save-folder",
            str(tmp_path),
        ]
    )
    task = nav.make_task(args)
    exp = nav.make_experiment(task, args)
    try:
        batch = next(iter(exp.collector))
        batch = exp.algorithm.process_batch("agents", batch)
        buffer = exp.replay_buffers["agents"]
        buffer.extend(batch)
        sample = buffer.sample()
        actor = exp.group_policies["agents"]
        old_log = sample["agents", "log_prob"].clone()
        action = sample["agents", "action"].clone()
        new_log = actor.get_dist(sample.clone()).log_prob(action)
        torch.testing.assert_close(
            new_log.reshape_as(old_log), old_log, atol=1e-4, rtol=0
        )
        assert sample["agents", "observation"].shape[-1] == (22 if mode == "lidar" else 9)
        assert task.config["obstacle_proximity_penalty"] == -0.01
        params = exp.losses["agents"].actor_network_params
        before = {k: v.detach().clone() for k, v in params.items(True, True)}
        exp._optimizer_loop("agents")
        for k, v in params.items(True, True):
            if k[-1] in ("A", "B", "C", "D", "base"):
                assert not torch.equal(v, before[k])
            if k[-1] == "initial":
                torch.testing.assert_close(v, before[k], atol=0, rtol=0)
        exp._save_experiment()
        checkpoint = next(exp.folder_name.glob("checkpoints/checkpoint_*.pt"))
        expected = actor.get_dist(sample.clone()).deterministic_sample.detach()
    finally:
        exp.close()
    restored = Experiment.reload_from_file(
        str(checkpoint), experiment_patch={"save_folder": str(tmp_path)}
    )
    try:
        actual = (
            restored.group_policies["agents"]
            .get_dist(sample.clone())
            .deterministic_sample
        )
        torch.testing.assert_close(actual, expected)
    finally:
        restored.close()


def test_private_partial_reset_and_freeze():
    net = model(1)
    torch.manual_seed(73)
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(std=0.2)
        obs = torch.randn(2, 1, 9)
        state = initial(net, 2)
        for t in range(7):
            _, state = net.step(obs, state, torch.full((2, 1, 1), t == 0))
        reset = torch.tensor([True, False]).view(2, 1, 1)
        out, next_state = net.step(obs, state, reset, freeze=~reset)
        cold, fresh = net.step(obs[:1], initial(net, 1), reset[:1])
        torch.testing.assert_close(out[:1], cold)
        for key in next_state:
            torch.testing.assert_close(next_state[key][:1], fresh[key])
        for i in range(2):
            key = f"weight{i}"
            torch.testing.assert_close(
                next_state[key][1], state[key][1], atol=0, rtol=0
            )
