"""Audit selected probes, matched counts, original event identity and map splits."""

import csv
import json

import numpy as np
import torch

from .probe18 import ARMS
from .repair import CAL, NEW, ROOT, jobs
from .repair_metrics import D, arrays, read, save


def check():
    models = []
    for s in range(3):
        for a in ARMS:
            path = D / "valid_models" / f"{a}-{s}.csv"
            with path.open() as f:
                rows = list(csv.DictReader(f))
            ck = torch.load(path.with_suffix(".pt"), weights_only=True)
            best = min(rows, key=lambda r: float(r["risk_loss"]))
            assert len(rows) == 10 and int(best["epoch"]) == ck["epoch"]
            assert all(x.isfinite().all() for x in ck["state"].values())
            models.append(dict(seed=s, arm=a, **best))
    save("selected_probes.csv", models)
    print("180 epochs, 18 validation minima OK")
    for b, s, c in jobs(CAL):
        r = read((b, s, c))
        with np.load(ROOT / "scores" / f"{b}-{s}-{c}.npz") as orig:
            np.testing.assert_array_equal(r["ids"], orig["ids"][:, 0])
            np.testing.assert_array_equal(r["times"], orig["times"])
            js = [list(orig["arms"]).index(a) for a in ("E0", "E2")]
            for old, k in [("safe", "safe"), ("events", "ev")]:
                np.testing.assert_allclose(
                    r[k][..., :2], orig[old][..., js], rtol=0, atol=1e-5
                )
                np.testing.assert_array_equal(r[k][..., 0], r[k][..., 2])
    with (ROOT / "tables" / "offline_lead.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] != "cal" or row["arm"] not in ("E0", "E2", "R0", "M0_1"):
                continue
            total = 0
            for b in CAL:
                with np.load(
                    ROOT / "scores" / f"{b}-{row['seed']}-{row['scene']}.npz"
                ) as orig:
                    total += int(
                        (
                            orig["safe"][:, list(orig["arms"]).index(row["arm"])]
                            > float(row["threshold"])
                        ).sum()
                    )
            assert total == int(row["fp"])
    print("All 24 old batches, riskOff, first impacts and peaks OK")
    for stage in ["old", "new"]:
        if not (D / f"{stage}_summary.csv").exists():
            continue
        cfg = json.loads((D / f"{stage}_cuts.json").read_text())
        for s in range(3):
            safe = np.concatenate(
                [
                    arrays(CAL[:1] if stage == "old" else NEW, s, c)["safe"]
                    for c in (4, 5)
                ]
            )
            cut = np.array(cfg[str(s)]["cuts"])
            assert np.all((safe > cut).sum(0) == cfg[str(s)]["fp"])
            for sc in range(4, 8):
                d = arrays(CAL[1:] if stage == "old" else NEW, s, sc)
                assert (
                    d["safe"].shape[0] == len(d["sid"]) and np.isfinite(d["ev"]).all()
                )
                if stage == "new":
                    names = list(d["names"])
                    np.testing.assert_array_equal(
                        d["ev"][:, :, names.index("B")],
                        d["ev"][:, :, names.index("R1.0")],
                    )
                    for a in ("R0.5", "R1.0", "R1.5"):
                        np.testing.assert_array_equal(
                            d["mae"][names.index("B")], d["mae"][names.index(a)]
                        )
                hit = d["ev"] > cut
                ms = d["times"][np.arange(len(hit))[:, None], hit.argmax(1)] * hit.any(
                    1
                )
                with (D / f"{stage}_seeds.csv").open(encoding="utf-8-sig") as f:
                    rows = [
                        r
                        for r in csv.DictReader(f)
                        if int(r["seed"]) == s
                        and int(r["scene"]) == sc
                        and r["mode"] == "frozen"
                    ]
                np.testing.assert_allclose(ms.mean(0), [float(r["lead"]) for r in rows])
        print(
            stage,
            "calibration, identity controls and independently reconstructed first alarms OK",
        )


if __name__ == "__main__":
    check()
