"""Validate raw paired rollouts and the archive. No retraining is done."""

import hashlib
from pathlib import Path
import torch

from .analysis import build, get
from .evaluate import REVIEW, archive_target
from .world import ROOT, REWARDS


def verify():
    for g in (*REWARDS, "HC1"):
        for seed in range(3):
            job = g, seed, "val", "on"
            if not archive_target(*job).exists():
                raise FileNotFoundError(archive_target(*job))
            get(*job)
    if (REVIEW / "eval").exists():
        from .review import build as corrected_build

        corrected_build()
    else:
        build()
    for line in (ROOT / "training.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    for name in ("maps", "runs", "eval"):
        assert not any((ROOT / name).rglob("*.partial"))
        assert not any((ROOT / name).rglob("*.part"))
    for path in (ROOT / "runs").glob("*/prefix.pt"):
        prefix = torch.load(path, weights_only=True, map_location="cpu")
        assert prefix["batch"] == 512
        for key in ["ao", "co"]:
            assert {v["step"].item() for v in prefix[key].values()} == {16384.0}
    print("Native validation, optimizer states and training hashes verified.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
