import numpy as np
import pytest
import torch

from examples.running.round17.run import brake, gate
from examples.running.round18.collect import EVENTS, digest, layout, setup
from examples.running.round18.events import cases, masks, post_reverse
from examples.running.round18.rules import EnvMemory
from examples.running.round18.verify import assets, bootstrap


def step(m, state=None, distance=0.5, **kw):
    raw = torch.ones(2, 77)
    raw[:, 20:52] = 1 - distance
    return m(raw[:, :16], raw, state or {}, **kw)


def test_time():
    m = EnvMemory()
    r, s, t = step(m)
    assert not r.any() and not t["g"].any() and not s["count"].any()
    k = s["pending"]["key"]
    raw = torch.ones(2, 77)
    raw[:, 20:52] = 0.4
    _, n, t = m(-raw[:, :16], raw, s)
    torch.testing.assert_close(t["e"], torch.ones_like(t["e"]))
    torch.testing.assert_close(n["W"], 0.1 * k[:, :, None] * t["e"][:, None])
    assert n["W"].shape == (2, 16, 8)
    assert {"rank", "key_entropy", "norm", "eta", "lam"} <= t.keys()


@pytest.mark.parametrize("tick", [-1, 0, 2, 200])
def test_order(tick):
    m = EnvMemory()
    with pytest.raises(ValueError):
        step(m, step(m)[1], tick=tick)


@pytest.mark.parametrize("arm", ["T0", "T1"])
def test_invalid(arm):
    m = EnvMemory(timing=arm)
    _, s, t = step(m, step(m)[1], 0.6)
    assert t["g"].all()
    raw = torch.zeros(2, 77)
    _, n, t = m(raw[:, :16], raw, s)
    assert not t["g"].any()
    torch.testing.assert_close(n["W"], s["W"] * 2 ** (-1 / 15))
    _, n, t = step(m, s, active=torch.zeros(2, dtype=torch.bool))
    assert not t["g"].any()
    _, n, t = step(m, s, reset=True)
    assert not n["W"].any() and not t["g"].any()


@pytest.mark.parametrize("field", ["timing", "direction", "magnitude"])
def test_invalid_name(field):
    with pytest.raises(ValueError):
        EnvMemory(**{field: "oops"})


@pytest.mark.parametrize("a", ["M0", "M1", "M3", "M4", "M6", "M7"])
def test_bound(a):
    m = EnvMemory(magnitude=a, eta0=1.0)
    s = step(m)[1]
    for i in range(6):
        _, s, t = step(m, s, 1e6 * (-1) ** i)
        assert torch.isfinite(s["W"]).all() and s["W"].abs().max() <= 1


def test_direction():
    m = EnvMemory()
    s = step(m)[1]
    r, n, t = step(m, s, 0.6)
    torch.testing.assert_close(t["eta"], 0.1 * t["e"].abs())
    m.direction = "D5"
    y, _, wrong = step(m, s, 0.6)
    torch.testing.assert_close(y, -r)
    torch.testing.assert_close(wrong["value"], -t["value"])
    m.direction = "D8"
    torch.testing.assert_close(step(m, s, 0.6)[0], r)
    _, _, z = step(m, n, 0.7)
    torch.testing.assert_close(z["value"], z["e"] - r)


def test_decay():
    m = EnvMemory()
    r, s, _ = step(m, step(m)[1], 0.6)
    m.magnitude = "M7"
    _, n, t = step(m, s, 0.7)
    k = s["pending"]["key"]
    assert r.shape == (2, 8)
    assert (t["feedback"] * k[:, :, None] * r[:, None]).sum() < 0
    assert n["W"].shape == (2, 16, 8)


def test_zero():
    m = EnvMemory(lam=1.0)
    _, s, _ = step(m, step(m)[1], 0.6)
    m.eta0 = 0.0
    torch.testing.assert_close(step(m, s)[1]["W"], s["W"])
    m.lam = 0.0
    assert not step(m, s)[1]["W"].any()


def test_masks():
    assert post_reverse(6).nonzero()[0].item() == 32
    assert not post_reverse(4).any()
    v = torch.ones(200, 1, dtype=torch.bool)
    y, e = masks(v, torch.tensor([200]), torch.tensor([-1]))
    assert y[-1].tolist() == [[True, False, False]] and not e[-1].any()


def test_assets():
    assets()
    m = layout(180001, 6)
    assert digest(m) == digest(layout(180001, 4))
    s = setup(m, 6)
    assert (s.kind == EVENTS.index("reverse")).all() and (s.onset == 32).all()


def test_boot():
    a = np.ones((3, 2, 4))
    np.testing.assert_array_equal(bootstrap(a, 20), bootstrap(a, 20))
    assert np.all(bootstrap(a, 20) == 1)
    assert cases(np.array([1, 1, 0]), np.array([0, 2, 1])) == (2, 1, 1)


def test_c0():
    u = torch.randn(256, 4, 2)
    clock = torch.zeros(256, 4, dtype=torch.long)
    _, fire, engaged = gate(
        clock, torch.zeros_like(clock, dtype=torch.bool), clock == 0
    )
    assert not fire.any() and torch.equal(brake(u, torch.randn_like(u), engaged), u)


def test_pending_corrupt():
    m = EnvMemory()
    s = step(m)[1]
    s["pending"]["tick"] = 11
    with pytest.raises(ValueError):
        step(m, s)


def test_gate_equivalence(tmp_path, monkeypatch):
    from examples.running.round17 import run
    from examples.running.round18 import collect as module
    from examples.running.round18 import smoke
    from examples.running.round18.collect import run as collect

    if (
        module.path((180001, 0, 6)).exists()
        and (smoke.ROOT / "trajectories" / "smoke.npz").exists()
    ):
        smoke.compare()
    else:
        # A temporary small native replay also works after cache cleanup.
        monkeypatch.setattr(module, "CACHE", tmp_path)

        def small(b, c):
            return layout(b, c)[:4]

        monkeypatch.setattr(run, "layout", small)
        monkeypatch.setattr(module, "layout", small)
        monkeypatch.setattr(run, "file", lambda *args: tmp_path / "control.npz")
        job = (180001, 0, 6)
        collect(job)
        run.simulate((job, "C0", "base", float("inf")))
        d = torch.load(module.path(job), weights_only=True)
        with np.load(tmp_path / "control.npz") as old:
            for k, name in [
                ("first", "first_time"),
                ("phase", "first_phase"),
                ("who", "who"),
                ("duration", "duration"),
                ("outcome", "outcome"),
            ]:
                np.testing.assert_array_equal(d[k].numpy(), old[name])


def test_prefix_invariance():
    from examples.running.round18.model import Predictor

    model = Predictor("R0", {})
    raw = torch.rand(9, 3, 77)
    d = {"raw": raw, "dist": 1 - raw[..., 20:52].unflatten(-1, (8, 4)).amax(-1)}
    base = torch.randn(9, 3, 8, 9)
    first = model(d, base, {})[0]
    d["raw"][5:] = 0
    d["dist"][5:] = 1
    base[5:] = 30
    torch.testing.assert_close(model(d, base, {})[0][:5], first[:5])


def test_cap_and_precision():
    for arm in ("M4", "M3"):
        m = EnvMemory(magnitude=arm, cap=0.01)
        _, s, t = step(m, step(m)[1], 0.7)
        if arm == "M4":
            assert (t["eta"] <= 0.01).all()
        else:
            _, n, u = step(m, s, 0.3)
            assert (u["eta"] < t["eta"]).all()


def test_wrong_names():
    from examples.running.round18.model import config

    with pytest.raises(ValueError):
        config("T99", {})


def test_holdout_split():
    from examples.running.round18.events import CAL, TEST, TRAIN, VAL
    from examples.running.round18.train import prepare

    assert len(set(TRAIN + VAL + CAL + TEST)) == 10
    with pytest.raises(AssertionError):
        prepare(TEST, 0)


def test_draws_keep_map_banks():
    from examples.running.round18.verify import samples

    x = samples(5, n=20)
    assert (x.reshape(20, 5, 256).sum(2) == 256).all()
    np.testing.assert_array_equal(x, samples(5, n=20))


def test_label_boundaries():
    valid = torch.arange(200)[:, None] < 40
    gap, echo = masks(valid, torch.tensor([75]), torch.tensor([40]))
    assert gap[39].all() and not gap[40].any()
    assert not echo[39].any() and echo[38, 0, 0]


def test_last_step_and_expiry():
    m = EnvMemory()
    with torch.no_grad():
        state = {}
        for t in range(200):
            _, state, _ = step(m, state, tick=t, trace=False)
        with pytest.raises(ValueError):
            step(m, state, tick=200)
        _, s, z = step(m, state, tick=0, reset=True)
        assert s["tick"] == 1 and not z["g"].any()


def test_r0_equals_inactive_cap():
    m = EnvMemory()
    _, s, _ = step(m)
    r, n, _ = step(m, s, 1e6)
    m.magnitude = "M4"
    m.cap = 0.3
    y, k, _ = step(m, s, 1e6)
    torch.testing.assert_close(y, r)
    torch.testing.assert_close(k["W"], n["W"])
