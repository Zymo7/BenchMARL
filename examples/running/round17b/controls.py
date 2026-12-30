"""Conditional stage, using unchanged deployment thresholds on new maps."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from .run import old, simulate, blocks, FRESH


def controls():
    cuts = {
        (int(r["seed"]), r["arm"]): float(r["cut"])
        for r in old.read("thresholds")
        if r["mode"] == "frozen" and r["group"] == "normal"
    }
    return [
        (b, a, "frozen", cuts[b[1], a])
        for b in blocks()
        if b[0] in FRESH
        for a in ["C1", "C3"]
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(10) as pool:
        for f in as_completed([pool.submit(simulate, j) for j in controls()]):
            print(f.result(), flush=True)
