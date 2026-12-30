"""Post-protocol latency diagnostic using the exact same C2 risk signal."""

from concurrent.futures import ProcessPoolExecutor
from .run import blocks, read, batch, torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    cuts = {
        int(r["seed"]): float(r["cut"])
        for r in read("thresholds")
        if (r["group"], r["mode"], r["arm"]) == ("normal", "matched", "C2")
    }
    with ProcessPoolExecutor(10) as pool:
        batch(
            pool, [(b, "C2", "delay", cuts[b[1]]) for b in blocks() if b[2] in [4, 5]]
        )
