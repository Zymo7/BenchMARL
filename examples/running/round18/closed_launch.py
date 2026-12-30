"""Freeze false-alarm budgets before any test intervention."""

import hashlib
import csv
import os
import torch
import numpy as np
from .closed18 import (
    OUT,
    CAL,
    TEST,
    SCENES,
    ARMS,
    file,
    blocks,
    batch,
    simulate,
    spans,
    thresholds,
)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def peaks(d, scene):
    safe = []
    for i, t in enumerate(d["first_time"]):
        for a in range(4):
            for lo, hi in spans(
                d["near"][:, i, a],
                d["length"][i, a],
                t,
                d["duration"][i],
                33 if scene >= 6 else 0,
            ):
                safe.append(d["scores"][lo:hi, i, a].max(0))
    return np.stack(safe)


def calibrate():
    rows = []
    for s in range(3):
        data = {}
        for sc in SCENES:
            chunks = []
            for bank in CAL:
                with np.load(file((bank, s, sc))) as src:
                    d = dict(src)
                assert not d["actions"].any()
                chunks.append(peaks(d, sc))
            data[sc] = np.concatenate(chunks)
        for sc in SCENES:
            for mode, values in [
                ("frozen", np.concatenate([data[4], data[5]])),
                ("matched", data[sc]),
            ]:
                cuts = thresholds(values, 5)
                fp = (values > cuts).sum(0)
                assert len(set(fp)) == 1
                for i, a in enumerate(ARMS):
                    rows.append(
                        dict(
                            seed=s,
                            scene=sc,
                            arm=a,
                            mode=mode,
                            threshold=float(cuts[i]),
                            safe=len(values),
                            fp=int(fp[i]),
                        )
                    )
    return rows


def launch():
    torch.set_num_threads(1)
    rows = calibrate()
    lock = OUT / "thresholds.sha256"
    path = OUT / "thresholds.csv"
    if not lock.exists():
        write("thresholds", rows)
        lock.write_text(
            hashlib.sha256(path.read_bytes()).hexdigest() + "  thresholds.csv\n"
        )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock.read_text().split()[0]
    with path.open(encoding="utf-8-sig") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in r.items()} for r in rows
        ]
    print("Thresholds locked", flush=True)
    cuts = {(r["seed"], r["scene"], r["arm"], r["mode"]): r["threshold"] for r in rows}
    jobs = []
    for sc in SCENES:
        for b in blocks(TEST):
            if b[2] != sc:
                continue
            jobs.append((b, "C0", "base", float("inf")))
            for a in ARMS:
                jobs.append((b, a, "frozen", cuts[b[1], sc, a, "frozen"]))
    for b in blocks(TEST):
        for a in ARMS:
            jobs.append((b, a, "matched", cuts[b[1], b[2], a, "matched"]))
    assert len(jobs) == 420
    print("Intervention smoke", simulate(jobs[3]), flush=True)
    batch([job for i, job in enumerate(jobs) if i != 3], int(os.getenv("WORKERS", 36)))


if __name__ == "__main__":
    launch()
