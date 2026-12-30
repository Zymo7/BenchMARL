"""Keep supervision and oracle geometry out of the predictor inputs."""

import json

import torch

from ..round16.data import past
from ..round16.train import cache_base, load
from .collect import EVENTS, digest, layout, path
from .events import STEPS, masks, post_reverse
from .verify import SRC


def read(job):
    bank, seed, scene = job
    d = torch.load(path(job), map_location="cpu", weights_only=True)
    hashes = json.loads((SRC / "assets.json").read_text())
    assert d["model"] == next(
        h for k, h in hashes.items() if k.endswith(f"R00-{seed}/prefix.pt")
    )
    assert (
        d["job"] == job
        and d["maps"]
        == digest(layout(bank, scene))
        == json.loads((SRC / "maps/manifest.json").read_text())[str(bank)][str(scene)]
    )
    assert d["features"].shape == (200, 256, 4, 77) and d["labels"].shape == (
        200,
        256,
        4,
        5,
    )
    assert d["kind"] == (EVENTS.index("reverse") if scene >= 6 else 0)
    assert scene < 6 or d["onset"] == 32
    assert torch.equal(d["post_reverse"], post_reverse(scene))
    assert not d["verifiable"][0].any()
    assert torch.equal(
        d["verifiable"][1:], (d["labels"][1:, ..., 0] * d["labels"][:-1, ..., 0]).bool()
    )
    return d


def sequence(d, seed):
    y = d["labels"].flatten(1, 2)
    raw = d["features"].flatten(1, 2)
    t = torch.arange(STEPS)[:, None]
    first = d["first"].repeat_interleave(4)
    duration = d["duration"].repeat_interleave(4)
    valid = y[..., 0].bool() & ((first < 0) | (t < first))
    assert torch.equal(valid, t < valid.sum(0))
    dist = 1 - raw[..., 20:52].unflatten(-1, (8, 4)).amax(-1).float()
    mask, echo = masks(valid, duration, first)
    gap = (
        torch.nn.functional.pad(y[..., 3], (0, 0, 0, 4), value=9)
        .unfold(0, 5, 1)
        .cummin(-1)
        .values[..., ::2]
        .clamp(0, 0.5)
    )
    radar = torch.stack([dist.roll(-h, 0) for h in (1, 3, 5)], -1)
    data = dict(
        raw=raw,
        dist=dist,
        prev=past(dist, 1),
        prev2=past(dist, 2),
        prior=past(raw[..., 52:60], 1),
        lag=past(raw[..., :16], 3),
        radar=radar,
        gap=gap,
        mask=mask,
        echo_mask=echo,
        near=y[..., 1] <= 0.4,
        small=y[..., 2] <= 0.4,
        valid=valid,
    )
    cache_base(load("E0", seed), data)
    return data
