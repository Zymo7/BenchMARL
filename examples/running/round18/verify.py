import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..round16_5.replay import digest, layout
from .events import BANKS

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/18_环境记忆更新规则"
SRC = ROOT / "source"
TABLE = ROOT / "tables"
CACHE = ROOT / "trajectories"


def assets():
    hashes = {}
    for file in (
        "17_闭环减速干预/模型及校准.sha256",
        "16_预测误差与环境记忆/校验.sha256",
    ):
        path = ROOT.parent / file
        for line in path.read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            if not (
                name.endswith(("best.pt", "prefix.pt"))
                or "/reverse-" in name
                and name.endswith(".pt")
            ):
                continue
            p = path.parent / name if name.startswith("./") else Path(name)
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, p
            hashes[str(p.relative_to(ROOT.parent) if p.is_absolute() else p)] = sha
    assert len([k for k in hashes if "prefix.pt" in k]) == 3
    assert len([k for k in hashes if "best.pt" in k]) >= 15
    return hashes


def samples(nb, n=10000, maps=256):
    rng = np.random.default_rng(18018)
    return (
        rng.multinomial(maps, np.full(maps, 1 / maps), size=(n, nb))
        .reshape(n, -1)
        .astype(float)
    )


def bootstrap(a, n=10000):
    # Seed x bank x map, with shared within-bank draws.
    weights = samples(a.shape[1], n, a.shape[2])
    return weights @ a.mean(0).ravel() / weights.shape[1]


def manifest():
    return {
        str(b): {str(sc): digest(layout(b, sc)) for sc in range(4, 8)} for b in BANKS
    }


def audit():
    for name, obj in [("assets.json", assets()), ("maps/manifest.json", manifest())]:
        path = SRC / name
        if path.exists():
            assert json.loads(path.read_text()) == obj
        else:
            path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    print("Verified weights, historical reverse caches and maps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=0)
    stage = parser.parse_args().stage
    audit()
    if stage:
        from .decision import decide

        decide(stage)
