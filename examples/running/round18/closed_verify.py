"""Independent counts, direct index bootstrap and threshold checks."""

import csv
import hashlib
import numpy as np
from .closed_diagnostics import OUT, read, write, NAMES


def dataset(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify():
    for name in ("thresholds", "coverage"):
        lock = OUT / (name + ".sha256")
        sha, file = lock.read_text().split()
        assert sha == hashlib.sha256((OUT / file).read_bytes()).hexdigest()
    assert len(list((OUT / "runs").glob("*.npz"))) == 489
    for name in ("thresholds", "coverage_cuts"):
        rows = dataset(name)
        groups = {}
        for r in rows:
            groups.setdefault((r["scene"], r["mode"], r["seed"]), []).append(
                int(r["fp"] if name == "thresholds" else r["count"])
            )
        assert all(len(a) == 3 and len(set(a)) == 1 for a in groups.values())
    for key in ("seeds", "banks", "paired", "outcomes", "alarms", "main_cases"):
        sub = [r for r in dataset(key) if r["mode"] == "frozen" and r["scene"] == "6"]
        assert sub == dataset("primary_" + key)
    rows = []
    rng = np.random.default_rng(18409)
    sampled = (
        rng.integers(0, 256, size=(10000, 5, 256), dtype=np.int32)
        + np.arange(5, dtype=np.int32)[None, :, None] * 256
    )
    pairs = dataset("paired") + dataset("coverage_paired")
    for mode in ("frozen", "matched", "coverage"):
        for sc in [6] if mode == "coverage" else [6, 7, 4, 5]:
            d = read(mode, sc)
            y = d["y"]
            assert y.shape == (5, 3, 256, 4)
            for j, a in enumerate(NAMES):
                for b in range(5):
                    for s in range(3):
                        f = (
                            OUT
                            / "runs"
                            / f"{180801 + b}-{s}-{sc}-{a}-{'base' if j == 0 else mode}.npz"
                        )
                        with np.load(f) as raw:
                            actual = (raw["gap"] <= 0.005).astype(int)
                            np.testing.assert_array_equal(
                                actual == 1, y[b, s, :, j] == 1
                            )
                            np.testing.assert_array_equal(raw["outcome"], y[b, s, :, j])
                            if j:
                                active = (
                                    np.arange(200)[:, None, None] < raw["length"][None]
                                )
                                actions = raw["actions"]
                                assert not np.any((actions > 0) & ~active)
                                start = (actions & 1) > 0
                                np.testing.assert_array_equal(
                                    (actions & 2) > 0,
                                    (
                                        start
                                        | np.pad(start[:-1], ((1, 0), (0, 0), (0, 0)))
                                    )
                                    & active,
                                )
            for r in pairs:
                if int(r["scene"]) != sc or r["mode"] != mode:
                    continue
                i, j = NAMES.index(r["ref"]), NAMES.index(r["arm"])
                for n, k in enumerate(("safe", "collision", "timeout")):
                    x = (y[..., j] == n).astype(int) - (y[..., i] == n)
                    assert np.isclose(100 * x.mean(), float(r[k]))
                    if sc != 6 or j != 3 or i == 0 or n == 2:
                        continue
                    bymap = x.sum(1).ravel()
                    actual = np.percentile(
                        bymap[sampled].sum((1, 2)) * 100 / 3840, [2.5, 97.5]
                    )
                    saved = np.array([float(r[k + "_lo"]), float(r[k + "_hi"])])
                    rows.append(
                        dict(
                            mode=mode,
                            ref=NAMES[i],
                            metric=k,
                            estimate=r[k],
                            lo=actual[0],
                            hi=actual[1],
                            max_deviation=abs(saved - actual).max(),
                        )
                    )
    write("independent_ci", rows)
    print(
        "489 runs, paired outcomes, active-only brakes, two-step gates, first-pass consistency and calibrated exposures OK"
    )
    print("maximum interval endpoint difference", max(r["max_deviation"] for r in rows))


if __name__ == "__main__":
    verify()
