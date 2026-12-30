import csv
import os
import numpy as np
from pathlib import Path

w = Path(os.environ["W"])
rows = list(csv.DictReader(open(w / "tables/episodes.csv", encoding="utf-8-sig")))
for a, b in [("A1", "A0"), ("A0", "A1")]:
    r = [
        x
        for x in rows
        if x["bank"].startswith("170")
        and x["scene"] == "4"
        and x[a] == "1"
        and x[b] != "1"
    ]
    d = np.array([int(x[a + "_first"]) - int(x["alarm"]) for x in r])
    print(
        a,
        len(r),
        [sum(int(x[a + "_" + k]) for x in r) for k in ("peer", "fixed", "moving")],
        np.percentile(d, [25, 50, 75]),
        sum(d <= 5),
        [sum((x["L"] == "1") + (x["R"] == "1") == i for x in r) for i in range(3)],
    )
