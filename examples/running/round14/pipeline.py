"""One process per GPU. The selection rule only opens stage-A validation logs."""

import csv
import gc
import hashlib
import json
import time

import torch
from .train import Job
from .world import ROOT, REWARDS


def selection():
    summary = {}
    for group in REWARDS:
        data = []
        for seed in range(3):
            with (ROOT / "runs" / f"{group}-{seed}" / "val.csv").open() as f:
                chosen = [
                    r for r in csv.DictReader(f) if int(r["batch"]) in (640, 704, 733)
                ]
                assert len(chosen) == 3
                data.extend(chosen)
        row = {
            k: sum(int(x[k]) for x in data) * 100 / (9 * 64)
            for k in data[0]
            if k != "batch"
        }
        for metric in ("safe", "hit", "timeout", "peer"):
            row[metric] = (row["static_" + metric] + row["moving_" + metric]) / 2
        summary[group] = row
    base = summary["R00"]
    valid = []
    for group, r in summary.items():
        r["passed"] = (
            r["hit"] <= base["hit"] - 3
            and r["safe"] >= base["safe"]
            and r["timeout"] <= base["timeout"] + 2
            and all(
                r[k] <= base[k] + 2
                for k in ("static_hit", "moving_hit", "static_peer", "moving_peer")
            )
        )
        if r["passed"]:
            valid.append((r["moving_hit"], -r["safe"], group))
    best = min(valid)[2] if valid else "R00"
    result = dict(selected=best, passed=bool(valid), scores=summary)
    dest = ROOT / "selection.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == result
    else:
        dest.write_text(json.dumps(result, indent=2))
    print("SELECTION", result, flush=True)
    return best


def train(group, seed, reward):
    path = ROOT / "runs" / f"{group}-{seed}"
    if (path / "actor.pt").exists():
        meta = json.loads((path / "settings.json").read_text())
        assert meta["batch"] == 733 and meta["reward"] == reward
        return
    if (path / "train.csv").exists():
        path.rename(path.with_name(path.name + ".interrupted." + str(time.time_ns())))
    with torch.cuda.stream(torch.cuda.Stream()):
        job = Job(group, seed, reward)
        job.run()
        torch.cuda.synchronize()
        del job
    gc.collect()
    torch.cuda.empty_cache()


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print("GPU", torch.cuda.get_device_name(), time.ctime(), flush=True)
    from pathlib import Path

    files = [Path(__file__).parent / f for f in ("world.py", "train.py", "pipeline.py")]
    files += [
        Path("benchmarl/models") / f for f in ("avoidance.py", "navigation_memory.py")
    ]
    files += [ROOT / "maps/manifest.json", ROOT / "README.md"]
    lock = ROOT / "training.sha256"
    hashes = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest()
        + "  "
        + str(f.resolve().relative_to(Path.cwd()))
        + "\n"
        for f in files
    )
    if lock.exists():
        assert lock.read_text() == hashes
    else:
        lock.write_text(hashes)
    for seed in range(3):
        for group in REWARDS:
            train(group, seed, group)
    best = selection()
    for g in (
        "HC1",
        "FF1",
        "GRU1",
        "HC0",
        "HB1",
        "HA1",
        "HA0",
        "HB0",
        "Lag3",
        "Joint",
        "FF0",
        "GRU0",
    ):
        for seed in range(3):
            train(g, seed, best)
    assert len(list((ROOT / "runs").glob("*/actor.pt"))) == 48
    print("DONE", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
