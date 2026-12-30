"""Verify three streaming predictors against independent full-trajectory formulas."""

import torch
import numpy as np
from .closed18 import OUT, CAL, file, Online, load, ARMS
from . import repair as rp
from .interventions import recur
from .gap_explore import inputs


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    rp.D = OUT
    rp.c.CACHE = OUT / "cache"
    rp.c.CACHE.mkdir(exist_ok=True)
    j = (CAL[0], 0, 6)
    print(rp.c.run(j), flush=True)
    d, z = rp.data(j)
    # The training cache truncates batches after the final valid pre-contact row.
    # Rebuild the full offline tensor for comparison through post-contact steps.
    full = load("E0", 0)(z)
    torch.testing.assert_close(
        full[z["valid"]], z["base"][z["valid"]], atol=1e-5, rtol=1e-5
    )
    z["base"] = full
    m = load("E2", 0)
    with np.load(file(j)) as a:
        for name, key in [
            ("outcome", "outcome"),
            ("first", "first_time"),
            ("phase", "first_phase"),
            ("who", "who"),
            ("duration", "duration"),
        ]:
            np.testing.assert_array_equal(d[name].numpy(), a[key])
        scores = a["scores"]
    _, _, _, _, pred = inputs(z, m)
    m.key.weight.zero_()
    m.key.bias.fill_(1.0)
    read, _ = recur(z, m, "B", 0)
    scalar = (
        z["base"][..., 8] - 25 * (z["dist"] - 0.12) + 1.5 * m.gain[8] * read
    ).amax(-1)
    expected = torch.stack((pred[..., 0], scalar, pred[..., 1]), -1).reshape(
        200, 256, 4, 3
    )
    for i, arm in enumerate(ARMS):
        online = Online(0, arm)
        logit = torch.stack([online.step(raw)[..., 0] for raw in d["features"]])
        torch.testing.assert_close(logit, expected[..., i], atol=2e-5, rtol=1e-5)
        np.testing.assert_array_equal(logit.numpy(), scores[..., i])
        print(
            arm, "max error", float((logit - expected[..., i]).abs().max()), flush=True
        )
    print("C0 collision, timing, actor and all scores verified")


if __name__ == "__main__":
    check()
