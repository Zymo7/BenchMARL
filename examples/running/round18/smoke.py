"""Independent same-job equivalence check against the original C0 harness."""

from unittest.mock import patch

import numpy as np
import torch

from ..round17 import run
from .data import read, sequence
from .verify import ROOT


def compare():
    job = (180001, 0, 6)
    d = read(job)
    b = sequence(d, 0)
    assert b["base"].isfinite().all()
    dest = ROOT / "trajectories" / "smoke.npz"
    with patch.object(run, "file", return_value=dest):
        run.simulate((job, "C0", "base", float("inf")))
    with np.load(dest) as old:
        for name, key in [
            ("duration", "duration"),
            ("outcome", "outcome"),
            ("first", "first_time"),
            ("phase", "first_phase"),
            ("who", "who"),
        ]:
            np.testing.assert_array_equal(d[name].numpy(), old[key])
        assert not old["actions"].any()
    print("C0 matched original for all 256 maps, no intervention", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare()
