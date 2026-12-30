from ..round17c.analysis import read
import numpy as np
from ..round17c.run import file
from collections import Counter


def cases():
    for r in read("episodes"):
        if r["scene"] != "4" or int(r["bank"]) < 173201:
            continue
        a, b, s = [r[k] == "1" for k in ["A0", "A1", "S"]]
        if a == s and a != b:
            yield (
                tuple(int(r[k]) for k in ("bank", "seed", "scene", "map")),
                "lost" if a else "fixed",
            )


def divergence(a, b, i):
    x, y = a[:, i], b[:, i]
    t = np.flatnonzero((x != y).any(1))[0]
    diff = x[t] != y[t]
    return (
        t,
        diff,
        "+".join(
            k
            for k, m in [
                ("veto", y[t] == 0),
                ("flip", x[t] * y[t] < 0),
                ("other", x[t] == 0),
            ]
            if (m & diff).any()
        ),
    )


if __name__ == "__main__":
    c = Counter()
    for (*b, i), kind in cases():
        a, s = [np.load(file(b, k))["turns"] for k in ("A1", "S")]
        c[kind, divergence(a, s, i)[2]] += 1
    print(c)
