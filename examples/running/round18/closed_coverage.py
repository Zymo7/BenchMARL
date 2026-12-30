"""Exploratory exposure check. Calibrate with untouched P3 calibration trajectories."""

import csv
import json
import hashlib
import torch
import numpy as np
from .closed18 import CAL, TEST, OUT, ARMS, batch
from .closed_launch import write
from . import closed_results as cr


def coverage():
    rows = []
    with (OUT / "thresholds.csv").open(encoding="utf-8-sig") as f:
        orig = {
            int(r["seed"]): float(r["threshold"])
            for r in csv.DictReader(f)
            if r["scene"] == "6" and r["arm"] == "E0" and r["mode"] == "frozen"
        }
    for s in range(3):
        teams = []
        for b in CAL:
            d = cr.data((b, s, 6))
            clock = np.arange(200)[:, None, None]
            ft = d["first_time"][None, :, None]
            valid = (clock < d["length"][None]) & ((ft < 0) | (clock < ft))
            teams.append(np.where(valid[..., None], d["scores"], -np.inf).max((0, 2)))
        peak = np.concatenate(teams)
        n = int((peak[:, 0] > orig[s]).sum())
        for j, a in enumerate(ARMS):
            t = orig[s] if j == 0 else float(np.sort(peak[:, j])[::-1][n])
            assert int((peak[:, j] > t).sum()) == n
            rows.append(
                dict(
                    seed=s,
                    scene=6,
                    arm=a,
                    mode="coverage",
                    threshold=t,
                    count=n,
                    total=len(peak),
                )
            )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = coverage()
    write("coverage_cuts", rows)
    p = OUT / "coverage_cuts.csv"
    (OUT / "coverage.sha256").write_text(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  coverage_cuts.csv\n"
    )
    print(rows, flush=True)
    jobs = [
        ((b, r["seed"], 6), r["arm"], "coverage", r["threshold"])
        for b in TEST
        for r in rows
    ]
    batch(jobs, 8)
    hashes = json.loads((OUT / "maps.json").read_text())
    actors = [cr.actor_for("prefix", s)[1] for s in range(3)]
    cuts = {(r["seed"], 6, r["arm"], "coverage"): r["threshold"] for r in rows}
    pairs = [
        cr.extract((b, s, 6), "coverage", cuts, hashes, actors)
        for b in TEST
        for s in range(3)
    ]
    arr = {
        k: np.stack([d[k] for d, _ in pairs]).reshape(5, 3, 256, 4) for k in pairs[0][0]
    }
    arr["diag"] = np.stack([x for _, x in pairs]).reshape(5, 3, 3, 5)
    with np.load(OUT / "episodes-frozen-6.npz") as src:
        for k, v in arr.items():
            if k != "diag":
                np.testing.assert_array_equal(v[..., :2], src[k][..., :2])
    np.savez_compressed(OUT / "episodes-coverage-6.npz", **arr)
    cr.tables([(6, "coverage")], "coverage_")
