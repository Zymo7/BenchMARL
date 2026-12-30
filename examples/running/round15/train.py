"""Run one independent static-only training arm."""

import sys
import torch
from ..round14.train import Job
from .maps import ROOT, StaticWorld, GROUPS, NAMES, maps


class StaticJob(Job):
    load_maps = staticmethod(maps)
    world_type = StaticWorld
    validation_layouts = NAMES[:4]


if __name__ == "__main__":
    group, seed = sys.argv[1:]
    assert group in GROUPS and seed in ("0", "1", "2")
    if group == "Lag3D4":
        from .window import WindowPolicy

        StaticJob.actor_type = WindowPolicy
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        job = StaticJob(group, int(seed), "R00", ROOT)
        assert not (job.directory / "train.csv").exists()
        job.run()
