from .lock import cases, divergence
from .run import NEW
from collections import Counter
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
    target = dict(cases())
    assert Counter(target.values()) == dict(lost=45, fixed=43)
    rows = []
    detail = []
    for b in sorted(blocks()):
        d = extract(b)
        group = (
            "confirm"
            if b[0] in NEW
            else "migration"
            if b[2] == 5
            else "cross"
            if b[0] in FRESH
            else "original"
        )
        z = {a: dict(np.load(file(b, a))) for a in ["A1", "S", "D"]}
        for i in range(256):
            r = dict(
                group=group,
                bank=b[0],
                seed=b[1],
                scene=b[2],
                map=i,
                **{k: v[i] for k, v in d.items()},
            )
            rows.append(r)
            r["SD_diff"] = int((z["S"]["turns"][:, i] != z["D"]["turns"][:, i]).any())
            for a in ["D", "S"]:
                if (z["A1"]["turns"][:, i] != z[a]["turns"][:, i]).any():
                    t, mask, k = divergence(z["A1"]["turns"], z[a]["turns"], i)
                    if a == "D":
                        assert k == "veto"
                else:
                    assert r[a] == r["A1"]
                    k = "none"
                r[a + "_diff"] = k
            if b + (i,) not in target:
                continue
            kind = target[b + (i,)]
            assert k == "veto"
            hit = z["S" if kind == "lost" else "A1"]
            who = hit["who"][i]
            lag = int(hit["first_time"][i]) - t - 1
            assert lag >= 0
            detail.append(
                dict(
                    **r,
                    kind=kind,
                    step=t + 1,
                    veto_agents=str(np.flatnonzero(mask).tolist()),
                    hit_agents=str(np.flatnonzero(who.any(1)).tolist()),
                    same=int(who[mask].any()),
                    moving=int(who[:, 2].any()),
                    lag=lag,
                )
            )
    write("cases", detail)
    write("episodes", rows)
    for k in ["lost", "fixed"]:
        rr = [r for r in detail if r["kind"] == k]
        print(
            k,
            len(rr),
            "D",
            Counter(int(r["D"]) for r in rr),
            "same,moving,lag<=5,SDdiff",
            *[sum(r[j] for r in rr) for j in ("same", "moving")],
            sum(r["lag"] <= 5 for r in rr),
            sum(r["SD_diff"] for r in rr),
            "lag quartiles",
            np.percentile([r["lag"] for r in rr], [25, 50, 75]),
        )
    rng = np.random.default_rng(174300)
    for g in ["original", "cross", "confirm", "migration"]:
        rr = [r for r in rows if r["group"] == g]

        def get(a):
            return (
                np.array([r[a] for r in rr])
                .reshape(-1, 3, 256)
                .transpose(0, 2, 1)
                .reshape(-1, 3)
            )

        x, y = get("A0") == 1, get("A1") == 1
        print(
            g,
            x.size,
            "SDdiff",
            get("SD_diff").sum(),
            "Sfirst",
            Counter(r["S_diff"] for r in rr),
        )
        for a in ARMS:
            h = get(a) == 1
            print(
                a,
                np.bincount(get(a).ravel(), minlength=3),
                h.sum(0),
                "avoid/add/keep/remove",
                (x & ~h).sum(),
                (~x & h).sum(),
                (x & ~y & ~h).sum(),
                (~x & y & ~h).sum(),
                "moving",
                get(a + "_moving").sum(),
                "turns",
                get(a + "_turn").sum(),
            )
        idx = rng.integers(len(x), size=(10000, len(x)))
        for k in range(3):
            delta = ((get("D") == k).astype(float) - (get("A1") == k)).mean(1) * 100
            print(
                k,
                round(delta.mean(), 3),
                np.percentile(delta[idx].mean(1), [2.5, 97.5]).round(3),
            )


if __name__ == "__main__":
    main()
