"""Compare risk sources under fixed steering logic, paired by map."""

import numpy as np
from .analysis import draws, write
from .controls import controls
from .run import file, blocks, FRESH, old, layout, digest


def run():
    cuts = {(b, a): c for b, a, _, c in controls()}
    for r in old.read("thresholds"):
        if r["mode"] == "frozen" and r["group"] == "normal" and r["arm"] == "C2":
            for b in blocks():
                if b[1] == int(r["seed"]):
                    cuts[b, "A1"] = float(r["cut"])
    out = []
    cis = []
    for group, sc in [("cross", [4]), ("swarm", [5]), ("normal", [4, 5])]:
        data = {}
        for a in ["C1", "C3", "A1"]:
            d = []
            for b in sorted(blocks()):
                if b[0] not in FRESH or b[2] not in sc:
                    continue
                with np.load(file(b, a)) as f:
                    assert f["threshold"] == cuts[b, a] and f["maps"] == digest(
                        layout(b[0], b[2])
                    )
                    assert (f["hits"].any(1) == (f["outcome"] == 1)).all()
                    d.append(f["outcome"])
            v = (
                np.stack(d)
                .reshape(2, 3, len(sc), 256)
                .transpose(0, 3, 1, 2)
                .reshape(512, 3, len(sc))
            )
            data[a] = v
            for seed in [0, 1, 2, "all"]:
                x = v if seed == "all" else v[:, seed]
                out.append(
                    dict(
                        group=group,
                        arm=a,
                        seed=seed,
                        n=x.size,
                        success=(x == 0).sum(),
                        collision=(x == 1).sum(),
                        timeout=(x == 2).sum(),
                    )
                )
        for a in ["C1", "C3"]:
            for j, k in enumerate(["success", "collision", "timeout"]):
                x = data["A1"] == j
                y = data[a] == j
                delta = (x.astype(float) - y).mean((1, 2)) * 100
                lo, hi = np.percentile(draws(512) @ delta, [2.5, 97.5])
                cis.append(
                    dict(
                        group=group,
                        ref=a,
                        metric=k,
                        diff=delta.mean(),
                        lo=lo,
                        hi=hi,
                        added=(x & ~y).sum(),
                        lost=(y & ~x).sum(),
                    )
                )
    write("controls", out)
    write("control_ci", cis)


if __name__ == "__main__":
    run()
