"""Decompose E2 correction magnitude, direction and MAE on the same samples."""

from concurrent.futures import ProcessPoolExecutor
import torch
from .train import load, cache_base, BATCH
from .score import groups
from .model import decode
from .data import sequence, slices, SEG
from .analysis import write


@torch.inference_mode()
def diagnose(seed):
    torch.set_num_threads(1)
    d = sequence("test", seed)
    base = load("E0", seed)
    model = load("E2", seed)
    cache_base(base, d)
    focus = dict(groups(d, "test"))["moving"]
    metrics = []
    for idx in torch.arange(d["valid"].shape[1]).split(BATCH):
        if not focus[:, idx].any():
            continue
        state = {}
        for j, b in enumerate(slices(d, idx)):
            result, state = model(b, b["base"], state)
            a = decode(b["base"], b["dist"])[1][..., 1].clamp(0, 0.5)
            z = decode(result, b["dist"])[1][..., 1].clamp(0, 0.5)
            y = b["gap"][..., 1]
            region = focus[j * SEG : j * SEG + len(y), idx] & b["mask"][..., 1]
            metrics.append(torch.stack([a[region], z[region], y[region]], 1))
    a, z, y = torch.cat(metrics).T
    result = []
    for window, mask in [
        ("all", y >= 0),
        ("contact", y <= 0.005),
        ("close", (y > 0.005) & (y <= 0.10)),
        ("other", y > 0.10),
    ]:
        error = (y - a)[mask]
        adjustment = (z - a)[mask]
        gain = error.abs() - (error - adjustment).abs()
        result.append(
            dict(
                seed=seed,
                window=window,
                n=len(gain),
                e0=error.abs().mean().item(),
                e2=(error - adjustment).abs().mean().item(),
                abs_delta=adjustment.abs().mean().item(),
                reduced=(gain > 1e-7).sum().item(),
                increased=(gain < -1e-7).sum().item(),
                saved=gain.clamp_min(0).sum().item(),
                lost=(-gain).clamp_min(0).sum().item(),
                mean_delta=adjustment.mean().item(),
                sector_gain=model.gain[0].item(),
                gap3_gain=model.gain[4].item(),
            )
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        rows = [r for block in pool.map(diagnose, range(3)) for r in block]
    write("corrections", rows)
