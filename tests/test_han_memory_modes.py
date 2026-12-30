import torch
from torchrl.data import Composite, Unbounded
from benchmarl.models.diff_han import DifferentiableHanConfig


def network(**options):
    torch.manual_seed(17)
    cfg = DifferentiableHanConfig(
        input_size=36, hidden_size=16, base_mode="interaction", d_scale=1.0, **options
    )

    def spec(name, n):
        return Composite({"agents": Composite({name: Unbounded((4, n))}, shape=(4,))})

    return cfg.get_model(
        spec("observation", 36),
        spec("logits", 4),
        "agents",
        True,
        4,
        False,
        True,
        "cpu",
        None,
    )


def test_memory_modes():
    fixed = network(retention=0.9)
    global_net = network(global_retention=True)
    off = network(disable_plasticity=True)
    x = torch.randn(2, 4, 36)
    state = {k: torch.randn(2, 4, *shape) for k, shape in fixed.shapes.items()}
    state["phase"].fill_(3)
    reset = torch.zeros(2, 4, 1, dtype=torch.bool)
    base, empty = off.step(x, state, reset)
    torch.testing.assert_close(base, fixed.action_head(fixed.encoder(x).tanh()))
    assert all(not t.any() for t in empty.values())
    logits, next_state = global_net.step(x, state, reset)
    torch.testing.assert_close((logits, next_state), fixed.step(x, state, reset))
    next_state["weight0"].sum().backward()
    assert global_net.retention_gate.logit.grad.abs().item() > 0
    with torch.no_grad():
        global_net.retention_gate.logit.fill_(1)
    assert global_net.retention_gate(x).unique().numel() == 1


def test_extra_retention_context():
    for mode in ("weight", "change"):
        net = network(adaptive_retention=True, gate_context=mode)
        base = network(adaptive_retention=True)
        x = torch.randn(2, 4, 36)
        state = {k: torch.randn(2, 4, *shape) for k, shape in net.shapes.items()}
        state["phase"].fill_(3)
        reset = torch.zeros(2, 4, 1, dtype=torch.bool)
        logits, nxt = net.step(x, state, reset)
        ref, expected = base.step(x, state, reset)
        torch.testing.assert_close(logits, ref)
        torch.testing.assert_close(nxt["weight0"], expected["weight0"])
        nxt["weight0"].sum().backward()
        assert net.retention_gate.weight.grad[:, 16:].abs().sum() > 0
        with torch.no_grad():
            net.retention_gate.weight[:, 16:].fill_(0.05)
            z = net.encoder(x).tanh()
            if mode == "change":
                torch.testing.assert_close(nxt["previous"], z)
            context = (
                state["weight0"].norm(dim=-1)
                if mode == "weight"
                else (z - state["previous"]).abs()
            )
            expected_gate = 0.8 + 0.2 * (context.sum(-1, keepdim=True) * 0.05).sigmoid()
            torch.testing.assert_close(
                net.retention_value(z, state["weight0"], state.get("previous")),
                expected_gate,
            )
            _, clean = net.step(x, state, torch.ones_like(reset))
            _, blank = net.step(
                x, {k: torch.zeros_like(v) for k, v in state.items()}, reset
            )
            torch.testing.assert_close(clean, blank)


def test_matched_static_correction():
    net = network(disable_plasticity=True, static_width=37)
    fixed = network(retention=0.9)
    x = torch.randn(3, 4, 36)
    state = {k: torch.randn(3, 4, *shape) for k, shape in fixed.shapes.items()}
    reset = torch.zeros(3, 4, 1, dtype=torch.bool)
    out, empty = net.step(x, state, reset)
    torch.testing.assert_close(out, fixed.action_head(fixed.encoder(x).tanh()))
    assert all(not t.any() for t in empty.values())
    out.sum().backward()
    assert net.static_correction[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.static_correction[-1].weight.fill_(0.01)
    a, _ = net.step(x, state, reset)
    b, _ = net.step(x, empty, ~reset)
    torch.testing.assert_close(a, b)
    assert not torch.equal(a, out)


def test_selective_retention():
    for mode in ("prediction", "channels"):
        net = network(adaptive_retention=True, gate_context=mode)
        obs = torch.randn(2, 4, 36)
        state = {k: torch.randn(2, 4, *shape) for k, shape in net.shapes.items()}
        state["phase"].fill_(3)
        reset = torch.zeros(2, 4, 1, dtype=torch.bool)
        x = net.encoder(obs).tanh()
        weight = state["weight0"]
        if mode == "prediction":
            with torch.no_grad():
                net.retention_gate.weight[:, 32:].fill_(0.1)
            _, masked = net.step(obs, state, reset, valid=reset)
            _, ref = net.step(obs, dict(state, previous=x), reset)
            torch.testing.assert_close(masked, ref)
            _, full = net.step(obs, state, reset)
            assert not torch.equal(full["weight0"], masked["weight0"])
            full["previous"].sum().backward()
            assert net.predictor.weight.grad.abs().sum() > 0
            assert net.encoder.weight.grad is None
        else:
            with torch.no_grad():
                net.local_gain[0].fill_(1)
            gate = net.retention_value(x, weight)
            assert gate.shape == x.shape and (gate.std(-1) > 0).all()
            _, full = net.step(obs, state, reset)
            full["weight0"].sum().backward()
            assert net.row_bias.grad.abs().sum() > 0
        clean = net.step(obs, state, ~reset)
        blank = net.step(obs, {k: torch.zeros_like(v) for k, v in state.items()}, reset)
        torch.testing.assert_close(clean, blank)


def test_auxiliary_gradient_and_gate_independence():
    net = network(adaptive_retention=True, gate_context="auxiliary")
    obs = torch.randn(2, 4, 36)
    state = {k: torch.randn(2, 4, *shape) for k, shape in net.shapes.items()}
    state["phase"].fill_(3)
    reset = torch.zeros(2, 4, 1, dtype=torch.bool)
    with torch.no_grad():
        net.retention_gate.weight.fill_(0.03)
    logits, nxt = net.step(obs, state, reset)
    alt = dict(state, previous=state["previous"] + 1)
    torch.testing.assert_close((logits, nxt), net.step(obs, alt, reset))
    nxt["previous"].square().mean().backward()
    assert net.predictor.weight.grad.abs().sum() > 0
    assert net.encoder.weight.grad.abs().sum() > 0
    assert net.retention_gate.weight.grad is None


def test_weight_change_gate():
    net = network(adaptive_retention=True, gate_context="weight_change")
    assert not hasattr(net, "predictor")
    obs = torch.randn(2, 4, 36)
    state = {k: torch.randn(2, 4, *shape) for k, shape in net.shapes.items()}
    state["phase"].fill_(3)
    reset = torch.zeros(2, 4, 1, dtype=torch.bool)
    with torch.no_grad():
        net.retention_gate.weight[:, 16:].fill_(0.02)
    x = net.encoder(obs).tanh()
    w = state["weight0"]
    expected = (w.norm(dim=-1) + (x - state["previous"]).abs()).sum(-1, keepdim=True)
    torch.testing.assert_close(
        net.retention_value(x, w, state["previous"]),
        0.8 + 0.2 * (0.02 * expected).sigmoid(),
    )
    _, nxt = net.step(obs, state, reset)
    torch.testing.assert_close(nxt["previous"], x)
    torch.testing.assert_close(
        net.step(obs, state, reset, valid=reset),
        net.step(obs, dict(state, previous=x), reset),
    )
