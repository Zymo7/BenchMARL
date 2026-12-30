"""Independently reconstruct headline numbers from archived per-step logits."""

import numpy as np
from .replay import ARMS, path, TEST, ONSET
from .events import read


def check():
    out = read("outcomes")
    for group, scenes, start in [("normal", [4, 5], 0), ("reverse", [6, 7], ONSET + 1)]:
        for seed in range(3):
            rows = [
                next(
                    r
                    for r in out
                    if (
                        r["group"],
                        r["method"],
                        r["seed"],
                        r["arm"],
                        r["pct"],
                        r["subset"],
                    )
                    == (group, "matched", str(seed), a, "5", "moving")
                )
                for a in ARMS
            ]
            thresholds = np.array([float(r["threshold"]) for r in rows])
            delays = []
            flags = []
            safe = []
            for bank in TEST:
                for scene in scenes:
                    with np.load(path((bank, seed, scene))) as file:
                        d = dict(file)
                    for i, f in enumerate(d["first"]):
                        if f >= start + 5:
                            agents = np.flatnonzero(
                                d["who"][i, :, 2] & (d["length"][i] == f)
                            )
                            if len(agents):
                                tt = np.full(len(ARMS), -1)
                                for t in range(f - 1, f - 6, -1):
                                    hit = (d["scores"][t, i, agents] > thresholds).any(
                                        axis=0
                                    )
                                    tt[hit] = 100 * (f - 1 - t) + 20 * min(
                                        5, d["phase"][i]
                                    )
                                delays.append(tt)
                                flags.append(tt >= 200 + 20 * min(5, d["phase"][i]))
                        for j in range(4):
                            true = (
                                np.where(d["near"][start : d["length"][i, j], i, j])[0]
                                + start
                            )
                            if not len(true):
                                continue
                            for run in np.split(
                                true, np.flatnonzero(np.diff(true) > 1) + 1
                            ):
                                if run[-1] + 5 > d["duration"][i] or (
                                    f > 0 and run[-1] + 5 >= f
                                ):
                                    continue
                                safe.append(
                                    (d["scores"][run, i, j] > thresholds).any(axis=0)
                                )
            fp = np.sum(safe, axis=0)
            assert (fp == len(safe) // 20).all()
            for j, r in enumerate(rows):
                assert (
                    int(r["fp"]) == fp[j]
                    and int(r["safe"]) == len(safe)
                    and int(r["n"]) == len(delays)
                )
                assert int(r["early_n"]) == np.sum(flags, axis=0)[j]
                np.testing.assert_allclose(
                    float(r["lead_ms"]), np.clip(delays, 0, None).mean(0)[j]
                )
            print(group, seed, len(delays), len(safe), fp.tolist(), "OK")
    for group in ["normal", "reverse"]:
        m = {
            r["metric"]: float(r["diff"])
            for r in read("mechanism")
            if r["group"] == group
        }
        target = next(
            float(r["diff"])
            for r in read("intervals")
            if (r["group"], r["method"], r["ref"], r["arm"], r["metric"])
            == (group, "matched", "E0", "E2", "lead_ms")
        )
        np.testing.assert_allclose(m["timing_part_ms"] + m["detection_part_ms"], target)
    print("All paired decompositions and primary counts verified.")


if __name__ == "__main__":
    check()
