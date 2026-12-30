import torch
import pytest
from examples.running.round16.data import past
from examples.running.round16.collect import layout, ONSET
from examples.running.round16.model import Base, Residual, ARMS, decode, loss
from examples.running.round15.evaluate import environment
from benchmarl.environments.vmas._universal_navigation import EVENTS


def synthetic():
    torch.manual_seed(543)
    raw = torch.rand(40, 6, 77)
    dist = 1 - raw[..., 20:52].unflatten(-1, (8, 4)).amax(-1)
    return dict(
        raw=raw,
        dist=dist,
        prev=past(dist, 1),
        prev2=past(dist, 2),
        prior=past(raw[..., 52:60], 1),
        lag=past(raw[..., :16], 3),
        radar=torch.rand(40, 6, 8, 3),
        gap=torch.rand(40, 6, 3),
        mask=torch.ones(40, 6, 3, dtype=torch.bool),
        echo_mask=torch.ones(40, 6, 3, dtype=torch.bool),
        near=torch.ones(40, 6, dtype=torch.bool),
    )


def test_matched_unseen_and_reverse():
    train, val, test, rev = [layout(k) for k in ("train", "val", "test", "reverse")]
    assert train[:, 26].max() < test[test[:, 26] > 0, 26].min()
    assert val[:, 26].max() < test[test[:, 26] > 0, 26].min()
    assert torch.equal(test[-len(rev) :], rev)
    s = environment(rev)
    start = torch.full_like(s.tick, ONSET)
    at = s.blocker_position(start)
    prev = s.blocker_position(start - 0.2)
    s.kind.fill_(EVENTS.index("reverse"))
    s.onset.fill_(ONSET)
    torch.testing.assert_close(at, s.blocker_position(start))
    torch.testing.assert_close(
        prev, s.blocker_position(start + 0.2), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("arm", ARMS[1:])
def test_causal_replay_and_segments(arm):
    d = synthetic()
    e = Base()
    p = Residual(arm)
    base = e(d)
    full, _ = p(d, base, {})
    # Neither unseen future observations nor privileged labels may change outputs.
    altered = {k: v.clone() for k, v in d.items()}
    for k, v in altered.items():
        if k in ("gap", "radar", "mask", "echo_mask", "near"):
            v.zero_()
        else:
            v[15:] = 0
    out, _ = p(altered, e(altered), {})
    torch.testing.assert_close(full[:15], out[:15], rtol=0, atol=0)
    parts = []
    state = {}
    for a, b in ((0, 32), (32, 40)):
        pred, state = p({k: v[a:b] for k, v in d.items()}, base[a:b], state)
        parts.append(pred)
    torch.testing.assert_close(torch.cat(parts), full)
    assert torch.equal(p(d, base, {}, "off")[0], base)
    err = loss(full, d)
    err.backward()
    assert all(
        x.grad is not None and torch.isfinite(x.grad).all() for x in p.parameters()
    )
    assert all(x.isfinite().all() for x in decode(full, d["dist"]))


def test_delta_updates_only_matured_innovation():
    d = synthetic()
    p = Residual("E2")
    base = Base()(d)
    first = {k: v[:1] for k, v in d.items()}
    out, st = p(first, base[:1], {})
    assert torch.equal(out, base[:1]) and not st["w"].any()
    expected = (d["dist"][0] + 0.1 * base[0, ..., 0]).clamp(0.0, 1.0)
    torch.testing.assert_close(st["forecast"], expected)
    second = {k: v[1:2].clone() for k, v in d.items()}
    second["dist"][0] = expected
    _, quiet = p(second, base[1:2], st)
    assert not quiet["w"].any()
    second["dist"][0] = expected + 0.02
    _, changed = p(second, base[1:2], st)
    assert changed["w"].abs().sum() > 0
    # Each column is a multiple of the previous key.
    direction = (st["key"].unsqueeze(-1) * changed["w"]).sum(-2)
    torch.testing.assert_close(
        changed["w"], direction.unsqueeze(-2) * st["key"].unsqueeze(-1)
    )
    assert torch.equal(p(d, base, {}, "freeze")[0], base)


def test_exact_control_budget():
    def count(arm):
        return sum(v.numel() for v in Residual(arm).parameters())

    assert count("E2") == count("E4") == 317


def test_recent_only_has_no_history_before_previous_observation():
    d = synthetic()
    p = Residual("E2")
    base = Base()(d)
    y = p(d, base, {}, "recent_only")[0]
    # Keep the same E0 and local observation features at t-1 and t.
    b = {k: v[-2:] for k, v in d.items()}
    short = p(b, base[-2:], {}, "recent_only")[0]
    torch.testing.assert_close(y[-1], short[-1])
    assert not torch.allclose(p(d, base, {})[0][-1], y[-1])


def test_no_contact_does_not_imply_zero_recall():
    import numpy as np
    from examples.running.round16.analysis import ratio

    result = ratio(np.array([0, 0, 1]), np.array([0, 2, 2]))
    assert np.isnan(result[0])
    np.testing.assert_array_equal(result[1:], [0, 0.5])
    assert np.isnan(result.mean())
