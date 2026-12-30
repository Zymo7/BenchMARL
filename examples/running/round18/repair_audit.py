"""Supplementary checks and event-level evidence, with no new selection."""

import json
import numpy as np
import torch
from .repair import BANKS, CAL, NEW, D, c, data
from .repair_metrics import read, save
from .interventions import load, recur


@torch.inference_mode()
def audit():
    seen = set()
    for bank in BANKS + NEW:
        for scene in (4, 5):
            layout = c.layout(bank, scene)
            assert torch.equal(layout, c.layout(bank, scene + 2))
            maps = {row.tobytes() for row in layout.numpy()}
            if bank in NEW:
                assert len(maps) == 256 and not seen.intersection(maps)
            seen.update(maps)
    print("1024 new maps unique, paired controls identical, no overlap")
    echo, cases = [], []
    for stage, banks in (("old", CAL[1:]), ("new", NEW)):
        cfg = json.loads((D / f"{stage}_cuts.json").read_text())
        for b in banks:
            for s in range(3):
                j = (b, s, 6)
                d, z = data(j)
                a = read(j)
                cut = np.array(cfg[str(s)]["cuts"])
                hit = a["ev"] > cut
                assert list(a["names"]) == cfg[str(s)]["names"]
                for i, row in enumerate(hit):
                    idx = a["ids"][i]
                    f = int(d["first"][idx])
                    cases.append(
                        dict(
                            bank=b,
                            seed=s,
                            map_id=idx,
                            contact=f,
                            phase=int(d["phase"][idx]),
                            **dict(
                                zip(
                                    a["names"],
                                    np.where(row, a["times"][i, :, None], 0).max(0),
                                )
                            ),
                        )
                    )
                if stage == "old":
                    model = load("E2", s)
                    r, _ = recur(z, model, "E2", 0)
                    y = (
                        (
                            z["radar"][..., 0]
                            - (z["dist"] + 0.1 * z["base"][..., 0]).clamp(0, 1)
                        )
                        * 10
                    ).clamp(-2, 2)
                    mask = z["echo_mask"][..., 0]
                    raw = json.loads((D / "results" / f"{b}-{s}-6.json").read_text())[
                        "echo"
                    ]
                    raw["E2"] = float((y - model.gain[0] * r)[mask].abs().mean())
                    echo.append(dict(seed=s, **raw))
    for name, banks in (("old", CAL[1:]), ("new", NEW)):
        save(name + "_first_alarms_ms.csv", [r for r in cases if r["bank"] in banks])
    save("echo.csv", echo)
    print(len(cases), "event records and echo comparisons verified")


if __name__ == "__main__":
    audit()
