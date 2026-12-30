"""Read-only convergence and completeness checks, in parallel with the trainer."""

import csv
import json
import math
import time
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/14_避障与避碰"


def read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [r for r in csv.DictReader(f) if None not in r.values()]


def check():
    out = []
    for folder in sorted((ROOT / "runs").glob("*-*")):
        if "interrupted" in folder.name:
            continue
        path = folder / "train.csv"
        rows = read(path)
        if not rows:
            continue
        vals = read(folder / "val.csv")
        recent = rows[-32:]

        def total(k):
            return sum(float(r[k]) for r in recent)

        def metrics(va):
            if not va:
                return {}
            return {
                k: round(
                    100
                    * sum(int(x["static_" + k]) + int(x["moving_" + k]) for x in va)
                    / (128 * len(va)),
                    3,
                )
                for k in ("safe", "hit", "timeout")
            }

        count = total("episodes")
        row = dict(
            group=folder.name,
            batch=int(rows[-1]["batch"]),
            complete=(folder / "actor.pt").exists(),
            train_safe=round(100 * total("safe") / max(1, count), 2),
            train_hit=round(100 * total("hit") / max(1, count), 2),
            train_reward=round(total("reward") / len(recent), 6),
            val_last=metrics(vals[-1:]),
            val_tail=metrics(vals[-3:]),
            val_previous=metrics(vals[-6:-3]),
            finite=all(math.isfinite(float(x)) for r in recent for x in r.values()),
            delay=int(time.time() - path.stat().st_mtime),
            gradient=max(float(r["peak_actor"]) for r in recent),
        )
        out.append(row)
    return out


def main():
    while True:
        rows = check()
        done = sum(row["complete"] for row in rows)
        active = [r for r in rows if not r["complete"]]
        alerts = [r for r in active if not r["finite"] or r["delay"] > 150]
        n = len(list((ROOT / "eval").glob("*/*.pt")))
        info = dict(
            time=time.ctime(),
            done=done,
            active=active,
            evaluated=n,
            alerts=alerts,
            free_GiB=round(shutil.disk_usage(ROOT).free / 2**30, 1),
        )
        with (ROOT / "health.jsonl").open("a") as stream:
            print(json.dumps(info), file=stream)
        if alerts:
            print(info, flush=True)
        if done == 48 or any(
            "Traceback" in line
            for line in (ROOT / "training.log").read_text().splitlines()[-20:]
        ):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
