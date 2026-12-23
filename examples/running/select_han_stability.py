"""Select one checkpoint per training seed using only the paired validation set.

Pass the short experiment root first and optionally the continuation root.
Each setting is ranked separately. Test episodes never enter the ranking.
"""

import argparse
import json
from pathlib import Path


def select(roots, setting, seed, validation_seed=6141, count=32):
    candidates = []
    for root in roots:
        folder = root / setting / str(seed) / "gate"
        prefix = f"eval_{validation_seed}_{count}_"
        for gate in folder.glob(prefix + "gate_*.json"):
            frame = int(gate.stem.split("_")[-1])
            blocked = folder / f"{prefix}blocked_{frame}.json"
            if not blocked.exists():
                continue
            a, b = [json.loads(f.read_text()) for f in (gate, blocked)]
            if a["checkpoint"] != b["checkpoint"]:
                raise ValueError("Validation layouts refer to different checkpoints")
            # Older runs pruned the initialization snapshot after training.
            if not Path(a["checkpoint"]).is_file():
                continue
            x, y = a["summary"]["safe"], b["summary"]["safe"]
            candidates.append(
                dict(frames=frame, gate=x, blocked=y, checkpoint=a["checkpoint"])
            )
    if not candidates:
        raise ValueError(f"No paired validation results for {setting} seed {seed}")
    return max(
        candidates,
        key=lambda r: (
            min(r["gate"], r["blocked"]),
            r["gate"] + r["blocked"],
            r["frames"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting")
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    print(
        json.dumps(
            {s: select(args.roots, args.setting, s) for s in args.seeds}, indent=2
        )
    )
