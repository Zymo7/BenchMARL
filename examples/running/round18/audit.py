"""Round-18 cache invariants and post-training checkpoint audit."""

import argparse
import csv
import json

import torch

from .data import read
from .events import BANKS, TRAIN, VAL
from .model import ARMS
from .train import frozen
from .verify import ROOT, SRC


def cache_audit():
    rows = []
    for b in BANKS:
        for s in range(3):
            for c in (6, 7) if b in TRAIN + VAL else (6, 7, 4, 5):
                d = read((b, s, c))
                if c in (4, 5):
                    r = read((b, s, c + 2))
                    assert torch.equal(d["features"][:33], r["features"][:33])
                    assert torch.equal(d["blocker"][:33], r["blocker"][:33])
                    assert not torch.equal(d["blocker"][33], r["blocker"][33])
                rows.append(
                    dict(
                        job=d["job"],
                        sha=d["model"],
                        maps=d["maps"],
                        episodes=len(d["duration"]),
                        steps=int(d["duration"].sum()),
                        kind=d["kind"],
                        onset=d["onset"],
                    )
                )
    print(len(rows), sum(x["episodes"] for x in rows), sum(x["steps"] for x in rows))
    (SRC / "maps" / "jobs.json").write_text(json.dumps(rows, indent=2))


def checkpoints():
    for s in range(3):
        for arm in ARMS:
            p = ROOT / "runs" / f"{arm}-{s}"
            meta = json.loads((p / "done.json").read_text())
            assert meta["seed"] == s and meta["arm"] == arm
            with (p / "curve.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["epoch"]) for r in rows] == list(range(1, 11))
            best = min(rows, key=lambda r: float(r["val_gap3"]))
            assert (
                int(best["epoch"]) == meta["selected"]
                and float(best["val_gap3"]) == meta["mae"]
            )
            model = frozen(s, arm)
            assert all(t.isfinite().all() for t in model.parameters())
            assert meta["params"] == 281 + (
                144 if arm == "C_abc" else 29 if arm == "T5" else 0
            )
        for a, b in zip(frozen(s, "R0").parameters(), frozen(s, "T0").parameters()):
            assert torch.equal(a, b)
    print(
        "75 models, 750 epochs, best validation checkpoints, parameter counts and T0/R0 equality OK"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    cache_audit() if args.cache else checkpoints()
