"""Sequences are time major. A prediction at t sees obs through t and command u_t."""

import math
import torch
from .collect import layout, digest, cache_file, parts, actor_for, STEPS

HORIZONS = (1, 3, 5)
SEG = 32


def past(x, n):
    return torch.cat([x[:1].expand(n, *x.shape[1:]), x[:-n]], 0)


def sequence(split, seed):
    m = layout(split)
    _, sha = actor_for("prefix", seed)
    chunks = []
    for j, part in enumerate(m.chunk(parts(split))):
        d = torch.load(
            cache_file(split, seed, j), weights_only=True, map_location="cpu"
        )
        assert (
            d["job"] == (split, seed, j)
            and d["model"] == sha
            and d["maps"] == digest(part)
        )
        chunks.append(d)
    raw = torch.cat([d["features"] for d in chunks], 1).flatten(1, 2)
    y = torch.cat([d["labels"] for d in chunks], 1).flatten(1, 2)
    first = torch.cat([d["first"] for d in chunks]).repeat_interleave(4)
    duration = torch.cat([d["duration"] for d in chunks]).repeat_interleave(4)
    tick = torch.arange(STEPS)[:, None]
    # First hit is indexed from 1; keep the action causing it.
    valid = y[..., 0].bool() & ((first < 0) | (tick < first))
    size = valid.sum(0)
    assert torch.equal(valid, tick < size)
    dist = 1 - raw[..., 20:52].view(STEPS, -1, 8, 4).amax(-1).float()
    radar = []
    gaps = []
    masks = []
    echo_masks = []
    for h in HORIZONS:
        # Label j is the minimum over all substeps of action j.
        gap = (
            torch.nn.functional.pad(y[..., 3], (0, 0, 0, h - 1), value=9)
            .unfold(0, h, 1)
            .amin(-1)
        )
        gaps.append(gap.clamp(0, 0.5))
        radar.append(torch.cat([dist[h:], torch.zeros_like(dist[:h])]))
        masks.append(valid & (tick + h <= duration))
        # The next observation must actually be recorded; avoid post-contact scans.
        echo_masks.append(
            valid & (tick + h < duration) & ((first < 0) | (tick + h < first))
        )
    return dict(
        raw=raw,
        dist=dist,
        prev=past(dist, 1),
        prev2=past(dist, 2),
        prior=past(raw[..., 52:60], 1),
        lag=past(raw[..., :16], 3),
        radar=torch.stack(radar, -1),
        gap=torch.stack(gaps, -1),
        mask=torch.stack(masks, -1),
        echo_mask=torch.stack(echo_masks, -1),
        near=y[..., 1] <= 0.4,
        small=y[..., 2] <= 0.4,
        valid=valid,
    )


def slices(data, indices, truncate=True):
    # Slice the columns once. Each agent has exactly one episode per sequence.
    length = (
        int(data["valid"].index_select(1, indices).sum(0).max()) if truncate else STEPS
    )
    chunk = {k: v[:length].index_select(1, indices) for k, v in data.items()}
    for start in range(0, length, SEG):
        yield {
            k: v[start : start + SEG].float()
            if v.dtype == torch.float16
            else v[start : start + SEG]
            for k, v in chunk.items()
        }


def local(d):
    raw = d["raw"]
    beams = raw[..., 20:52].unflatten(-1, (8, 4))
    angle = (torch.arange(8, dtype=raw.dtype) * 4 + 1.5) * (math.pi / 16)
    basis = torch.stack([angle.cos(), angle.sin()], 1)
    proj = raw[..., 16:20].unflatten(-1, (2, 2))
    radial = proj @ basis.T
    lateral = proj @ torch.stack([-basis[:, 1], basis[:, 0]])
    dist = d["dist"]
    return torch.cat(
        [
            beams,
            torch.stack(
                [
                    dist,
                    d["prev"],
                    d["prev2"],
                    raw[..., 52:60],
                    raw[..., 60:68],
                    raw[..., 68:76],
                    radial[..., 0, :],
                    lateral[..., 0, :],
                    radial[..., 1, :],
                    lateral[..., 1, :],
                    dist.roll(1, -1),
                    dist.roll(-1, -1),
                ],
                -1,
            ),
            raw[..., :16].unsqueeze(-2).expand(-1, -1, 8, -1),
        ],
        -1,
    )
