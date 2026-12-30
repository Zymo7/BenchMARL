import torch
from examples.running.round17.run import Online, brake, gate, blocks, ARMS
from examples.running.round16.model import Base, Residual, decode
from examples.running.round16.data import past


def test_bounded_longitudinal_brake():
    u = torch.tensor([[0.9, 0.1], [0.2, 0.1], [-0.95, 0.2], [1.0, -1.0], [0.1, 0.0]])
    v = torch.tensor([[0.4, 0.0], [0.0, 0.0], [0.4, 0.0], [0.3, -0.1], [0.02, 0.0]])
    y = brake(u, v, torch.ones(5, dtype=torch.bool))
    torch.testing.assert_close(
        y[:3], torch.tensor([[-0.1, 0.1], [0.2, 0.1], [-0.95, 0.2]])
    )
    torch.testing.assert_close(y[4], torch.tensor([-0.15, 0.0]))
    assert (y.abs() <= 1).all() and ((y - u).norm(dim=-1) <= 1.000001).all()
    assert ((v * (y - u)).sum(-1) <= 0).all()
    assert torch.equal(brake(u, v, torch.zeros(5, dtype=torch.bool)), u)


def test_gate_pulses_and_refractory():
    clock = torch.zeros(3, dtype=torch.long)
    active = torch.tensor([True, True, False])
    on = []
    for t in range(11):
        clock, start, engaged = gate(clock, torch.tensor([True, t == 1, True]), active)
        assert start.tolist() == [t % 5 == 0, t == 1, False]
        on.append(engaged.tolist())
    assert on == [[t % 5 in (0, 1), t in (1, 2), False] for t in range(11)]


def test_streaming_predictions_equal_original_batch_equations(monkeypatch):
    torch.manual_seed(246)
    models = {"E0": Base(), "E2": Residual("E2")}
    monkeypatch.setattr("examples.running.round17.run.load", lambda k, s: models[k])
    raw = torch.rand(46, 3, 4, 77)
    inp = raw.half().float().flatten(1, 2)
    dist = 1 - inp[..., 20:52].unflatten(-1, (8, 4)).amax(-1)
    d = dict(raw=inp, dist=dist, prev=past(dist, 1), prev2=past(dist, 2))
    with torch.no_grad():
        base = models["E0"](d)
        online = Online(0, "C0")
        full = torch.stack([online.step(x) for x in raw])
        for j, a in enumerate(ARMS):
            net = Online(0, a)
            single = torch.stack([net.step(x)[..., 0] for x in raw])
            torch.testing.assert_close(single, full[..., j], atol=0, rtol=0)
            out = (
                base
                if j == 0
                else models["E2"](d, base, {}, "on" if j == 1 else "recent_only")[0]
            )
            torch.testing.assert_close(
                single,
                decode(out, dist)[2][..., 2].view_as(single),
                atol=1e-5,
                rtol=1e-5,
            )


def test_fresh_map_ids():
    from examples.running.round16_5.replay import CAL, TEST

    assert len(blocks()) == len(set(blocks())) == 42
    assert not {b[0] for b in blocks()}.intersection(CAL + TEST)


def test_warning_timing_is_specific_to_first_contact_participant():
    import numpy as np
    from examples.running.round17.analysis import warnings

    data = dict(
        first_time=np.array([6]),
        first_phase=np.array([3]),
        scores=np.zeros((7, 1, 4, 3)),
        length=np.full((1, 4), 7),
        who=np.zeros((1, 4, 3), dtype=bool),
    )
    data["who"][0, 1, 2] = True
    data["scores"][0, 0, 2, :] = 1
    data["scores"][1, 0, 1, 0] = 1
    data["scores"][5, 0, 1, 1] = 1
    starts, lead = warnings(data, np.array([0.5, 0.5, 0.5]))
    assert starts.tolist() == [[1, 1, 1]]
    assert lead.tolist() == [[460, 60, -1]]


def test_longitudinal_brake_cannot_boost_forward_impulse():
    torch.manual_seed(17)
    u = torch.rand(5000, 2) * 2 - 1
    v = torch.randn_like(u) * 0.2
    y = brake(u, v, torch.ones(5000, dtype=torch.bool))
    assert torch.all((y - u).norm(dim=-1) <= 1.000001)
    assert torch.all(((y - u) * v).sum(-1) <= 1e-7)
    assert torch.all(y.abs() <= 1)
