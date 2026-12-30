import numpy as np
import torch

from .interventions import ARMS, data, events, features, inputs, load, net, recur
from .offline import warnings


@torch.inference_mode()
def check():
    d, z = data((180101, 0, 6))
    raw = z["raw"]
    m = load("E2", 0)
    xx = inputs(d, z, 0.08)
    for a in ARMS:
        assert net(a)(features(xx[:2], a)).shape == (2, 1024, 9)
    sample = {k: v[:16, :20] for k, v in z.items()}
    for arm in ["B", "T", "D", "M", "S", "E2"]:
        r, tr = recur(sample, m, arm, 0.08, torch.ones(8), 0.1)
        assert torch.isfinite(tr).all()
        if arm == "E2":
            torch.testing.assert_close(r, m.delta(sample, sample["base"], {}, "on")[0])
        if arm == "B":
            base = r
        if arm == "S":
            torch.testing.assert_close(r[1], -base[1])
        sub = {k: v[:9] for k, v in sample.items()}
        torch.testing.assert_close(
            r[:9], recur(sub, m, arm, 0.08, torch.ones(8), 0.1)[0]
        )
    scores = raw[:, :, :3].contiguous().numpy()
    a = events(d, z, scores, 6)
    b = warnings(d, z, scores, 6)
    for k, ref in [("safe", "safe"), ("ev", "events"), ("times", "times")]:
        np.testing.assert_array_equal(a[k], b[ref])
    print("probe dimensions, recurrence, causal prefixes, signs and event matching OK")


if __name__ == "__main__":
    check()
