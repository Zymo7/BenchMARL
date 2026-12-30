"""Independent checks of locking, paired sums, counts and frozen-budget alarms."""

import hashlib
import json

import numpy as np

from .offline import CAL, LOCK, NAMES, TEST, names, retrieve
from .summary import read_table
from .verify import ROOT, SRC


def check():
    assert (
        hashlib.sha256((ROOT / "preregistration.md").read_bytes()).hexdigest()
        == (SRC / "protocol.sha256").read_text().split()[0]
    )
    config = json.loads(LOCK.read_text())
    raw = read_table("offline_lead")
    for seed in range(3):
        lock = config["calibration"][str(seed)]
        cut = np.array([lock["cuts"][a] for a in names(seed)])
        safe = np.concatenate(
            [retrieve((b, seed, c))["safe"] for b in CAL for c in (4, 5)]
        )
        assert lock["n"] == len(safe)
        assert (
            np.all((safe > cut).sum(0) == lock["fp"]) and lock["fp"] <= len(safe) * 0.05
        )
        for scene in range(4, 8):
            for banks, split in [(CAL, "cal"), (TEST, "test")]:
                rows = [retrieve((b, seed, scene)) for b in banks]
                for r in rows:
                    np.testing.assert_allclose(
                        r["errors"].sum(1), r["totals"][:, 0, 4, 1]
                    )
                    assert r["n"].sum() == r["counts"][0, 4, 1]
                    assert np.array_equal(
                        r["totals"][NAMES.index("R0")], r["totals"][NAMES.index("T0")]
                    )
                    if scene >= 6:
                        assert (r["ids"][:, 1] >= 38).all()
                        assert np.isfinite(r["stats"]).all()
                        assert (
                            r["stats"][:, :, 5]
                            <= r["stats"][:, :, 0] * np.sqrt(128) + 1e-4
                        ).all()
                # Reconstruct first alert using the first crossing, independently of max lead.
                z = np.concatenate([r["events"] for r in rows]) > cut
                times = np.concatenate([r["times"] for r in rows])
                ms = times[np.arange(len(z))[:, None], z.argmax(1)] * z.any(1)
                by_arm = {
                    r["arm"]: r
                    for r in raw
                    if r["split"] == split
                    and int(r["scene"]) == scene
                    and int(r["seed"]) == seed
                }
                np.testing.assert_allclose(
                    ms.mean(0), [float(by_arm[a]["lead_ms"]) for a in names(seed)]
                )
    print(
        "84 score batches, masks, paired sums, model equality, norm bounds, budget and lead reconstruction OK"
    )


if __name__ == "__main__":
    check()
