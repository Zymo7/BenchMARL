"""Check first warning reconstruction, map accounting, streaming vs batch MAE."""

import csv
import json
import torch
import numpy as np
from .confirm18 import setup, Y, D, BANK, WINDOWS, rp, path, jobs, pool
from .gap_step import GapRisk
from . import repair_metrics as mt


@torch.inference_mode()
def step(s):
    j = (BANK[0], s, 6)
    _, z = rp.data(j)
    model = GapRisk(s)
    state = None
    rows = []
    for raw in z["raw"][:62]:
        g, _, state = model.step(raw, state)
        rows.append(g)
    errors = (torch.stack(rows) - z["gap"][:62, :, 1]).abs() * (
        z["mask"][:62, :, 1] & z["small"][:62]
    )
    with np.load(path(j)) as a:
        i = list(a["gapnames"]).index("dynamic")
        for k, (start, end) in enumerate(WINDOWS.values()):
            if end > 62:
                continue
            expected = a["mae"][i, k]
            got = errors[start:end].double().view(-1, 256, 4).sum((0, 2)).numpy()
            np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)
    return s, "streaming gap vs batch, 256 maps OK"


def audit():
    mt.path = path
    mt.D = Y
    cuts = json.loads((D / "new_cuts.json").read_text())
    with (Y / "lead_seeds.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cases = []
    for b, s, sc in jobs(BANK):
        with np.load(path((b, s, sc))) as a:
            assert a["mae"].shape[2] == 256 and np.isfinite(a["mae"]).all()
            assert len(np.unique(a["ids"])) == len(a["ids"])
            assert np.all(np.diff(a["times"], axis=1) < 0)
            assert len(a["sid"]) == len(a["safe"])
            if sc == 6:
                alarm = a["ev"][:, :, :2] > np.array(cuts[str(s)]["cuts"])[[0, 6]]
                for i, idx in enumerate(a["ids"]):
                    lead = a["times"][i, alarm[i].argmax(0)] * alarm[i].any(0)
                    cases.append(
                        dict(bank=b, seed=s, map=idx, E0=lead[0], dynamic=lead[1])
                    )
    mt.save("cases.csv", cases)
    for r in rows:
        sc, s = int(r["scene"]), int(r["seed"])
        a = mt.arrays(BANK, s, sc)
        j = list(a["names"]).index(r["arm"])
        t = float(r["threshold"])
        if r["mode"] == "fixed":
            assert t == cuts[str(s)]["cuts"][[0, 6, 2][j]]
        hit = a["ev"][:, :, j] > t
        ms = a["times"][np.arange(len(hit)), hit.argmax(1)] * hit.any(1)
        assert (a["safe"][:, j] > t).sum() == int(r["fp"])
        assert (~hit.any(1)).sum() == int(r["miss"])
        np.testing.assert_allclose(ms.mean(), float(r["lead"]))
    print(
        "60 batches,",
        len(cases),
        "main events,",
        len(rows),
        "seed metrics OK",
        flush=True,
    )
    pool(step, range(3), 3)


if __name__ == "__main__":
    setup()
    audit()
