import csv
import numpy as np
from .run import ROOT, ARMS, FRESH, blocks, file, layout, digest
from ..round17.analysis import first_time

TABLE = ROOT / "tables"


def write(name, rows):
    TABLE.mkdir(exist_ok=True)
    with (TABLE / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (TABLE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def extract(b):
    bank, s, sc = b
    cols = {}
    for j, a in enumerate(ARMS):
        with np.load(file(b, a)) as f:
            d = dict(f)
        assert d["maps"] == digest(layout(bank, sc)) and tuple(d["block"]) == b
        assert np.array_equal(d["hits"].any(1), d["outcome"] == 1)
        assert np.array_equal(d["gap"] <= 0.005, d["outcome"] == 1)
        assert (d["duration"][d["outcome"] == 2] == 200).all()
        mask = d["actions"]
        fired = mask & 1 != 0
        first = first_time(fired.any(2))
        who = fired[np.maximum(first - 1, 0), np.arange(256)]
        if not j:
            zero = d
            t = first
            agents = who
        else:
            assert d["actor"] == zero["actor"] and d["threshold"] == zero["threshold"]
            assert np.array_equal(t, first) and np.array_equal(agents, who)
            for k in ["outcome", "first_time", "first_phase", "hits", "duration"]:
                assert np.array_equal(d[k][t < 0], zero[k][t < 0])
            turn = d["turns"]
            assert not ((turn != 0) & ((mask & 2) == 0)).any()
            assert not ((turn[1:] * turn[:-1]) < 0).any()
            if a == "L":
                assert (turn >= 0).all()
            if a == "R":
                assert (turn <= 0).all()
        for lag in range(1, 5):
            assert not (fired[lag:] & fired[:-lag]).any()
        hits = d["hits"]
        cols.update(
            {
                a: d["outcome"],
                a + "_first": d["first_time"],
                a + "_peer": hits[:, 0],
                a + "_fixed": hits[:, 1] | (hits[:, 2] & (sc < 4)),
                a + "_moving": hits[:, 2] & (sc >= 4),
                a + "_dur": d["duration"],
                a + "_starts": fired.sum((0, 2)),
                a + "_changes": ((mask & 4) != 0).sum((0, 2)),
            }
        )
        cols[a + "_turn"] = (
            (d["turns"] != 0).sum((0, 2)) if a != "A0" else np.zeros(256, dtype=int)
        )
    cols["alarm"] = t
    return cols


def main():
    rng = np.random.default_rng(173301)
    data = {b: extract(b) for b in blocks()}
    write(
        "episodes",
        [
            dict(
                bank=b[0],
                seed=b[1],
                scene=b[2],
                map=i,
                **{k: v[i] for k, v in d.items()},
            )
            for b, d in data.items()
            for i in range(256)
        ],
    )
    for name, new, scene in [
        ("original", False, 4),
        ("cross", True, 4),
        ("migration", True, 5),
    ]:
        bs = sorted(b for b in data if (b[0] in FRESH) == new and b[2] == scene)

        def get(k):
            return (
                np.stack([data[b][k] for b in bs])
                .reshape(-1, 3, 256)
                .transpose(0, 2, 1)
                .reshape(-1, 3)
            )

        x, y, z = [get(a) == 1 for a in ARMS]
        print(name, x.size)
        for a in ARMS:
            h = get(a) == 1
            print(
                a,
                np.bincount(get(a).ravel(), minlength=3),
                h.sum(0),
                "avoid/add",
                (x & ~h).sum(),
                (~x & h).sum(),
                "moving",
                get(a + "_moving").sum(),
                "turns",
                get(a + "_turn").sum(),
            )
        print(
            "retained,other saves,removed harms,new harms",
            (x & ~y & ~z).sum(),
            (x & y & ~z).sum(),
            (~x & y & ~z).sum(),
            (~x & ~y & z).sum(),
        )
        idx = rng.integers(len(x), size=(10000, len(x)))
        for ref in ["A0", "A1"]:
            for k in range(3):
                delta = ((get("S") == k).astype(float) - (get(ref) == k)).mean(1) * 100
                print(
                    ref,
                    k,
                    round(delta.mean(), 3),
                    np.percentile(delta[idx].mean(1), [2.5, 97.5]).round(3),
                )


if __name__ == "__main__":
    main()
