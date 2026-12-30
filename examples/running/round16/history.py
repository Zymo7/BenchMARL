"""Exploratory readout check, separate from all selection and decision code."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .analysis import arrays, draws, write
from .data import sequence
from .score import predict, groups, SPLITS
from .train import load, cache_base


@torch.inference_mode()
def recent(seed):
    torch.set_num_threads(1)
    data = sequence("test", seed)
    cache_base(load("E0", seed), data)
    error = predict(data, "E2", load("E2", seed), mode="recent_only")[0][..., 1]
    n = SPLITS["test"][1]

    def by_map(x):
        return x.double().sum(0).reshape(-1, n, 4).sum((0, 2)).numpy()

    answer = {}
    for group, focus in groups(data, "test"):
        include = focus & data["mask"][..., 1]
        answer[group] = by_map(error * include), by_map(include)
    return answer


def build():
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(recent, range(3)))
    stats = []
    for group in rows[0]:
        err, n = (np.stack(v) for v in zip(*(row[group] for row in rows)))
        ref = arrays("E2", group)
        np.testing.assert_array_equal(n, ref["n"][..., 1])
        full = ref["error"][..., 1]
        base = arrays("E0", group)["error"][..., 1]
        per_seed = [v.sum(1) / n.sum(1) for v in (base, err, full)]
        ma, mb, mc = (v.mean() for v in per_seed)
        sampled_n = draws() @ n.T
        boot = [((draws() @ v.T) / sampled_n).mean(1) for v in (err, full)]
        lo, hi = np.percentile(100 * (1 - boot[1] / boot[0]), [2.5, 97.5])
        delta = 100 * (1 - per_seed[2] / per_seed[1])
        stats.append(
            dict(
                group=group,
                e0=ma,
                recent_only=mb,
                e2=mc,
                recent_vs_e0=100 * (1 - mb / ma),
                e2_vs_recent=100 * (1 - mc / mb),
                lo=lo,
                hi=hi,
                seed0=delta[0],
                seed1=delta[1],
                seed2=delta[2],
            )
        )
    write("history", stats)


if __name__ == "__main__":
    build()
