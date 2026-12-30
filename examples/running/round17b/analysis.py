import csv
from functools import lru_cache
import numpy as np
from .run import ROOT, ARMS, FRESH, old, blocks, file, layout, digest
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
    cols["alarm"] = t
    # Ordered safety preference S > T > C, computed only after rollout.
    for key, choices in [("A2", ["L", "R"]), ("best", ["L", "R", "A0"])]:
        cols[key] = np.array([0, 2, 1])[
            np.min([np.array([0, 2, 1])[cols[a]] for a in choices], 0)
        ]
    return cols


@lru_cache(None)
def draws(n):
    return (
        np.random.default_rng(172333)
        .multinomial(n, np.full(n, 1 / n), size=10000)
        .astype(float)
        / n
    )


def summarize(group, part):
    keys = sorted(part)
    d = {k: np.concatenate([part[b][k] for b in keys]) for k in part[keys[0]]}
    bank, s, scene = (np.repeat([b[i] for b in keys], 256) for i in range(3))
    ids = np.tile(np.arange(256), len(keys)) + (bank - bank.min()) * 256
    n = int(ids.max() + 1)
    assert np.all(np.bincount(ids) == len(s) // n)
    rows = []
    pairs = []
    ci = []
    for a in [*ARMS, "A2", "best"]:
        for seed in [0, 1, 2, "all"]:
            m = (s == seed) if seed != "all" else np.ones(len(s), bool)
            x = d["A0"][m]
            y = d[a][m]
            v = {
                k: int((y == i).sum())
                for i, k in enumerate(["success", "collision", "timeout"])
            }
            extra = {
                k: int(d[a + "_" + k][m].sum()) if a in ARMS else ""
                for k in ["peer", "fixed", "moving", "starts", "changes"]
            }
            rows.append(
                dict(
                    group=group,
                    seed=seed,
                    arm=a,
                    n=len(y),
                    alert=(d["alarm"][m] > 0).sum(),
                    **v,
                    **{k + "_pct": 100 * r / len(y) for k, r in v.items()},
                    **extra,
                )
            )
            mat = np.bincount(3 * x + y, minlength=9).reshape(3, 3)
            pairs.append(
                dict(
                    group=group,
                    seed=seed,
                    arm=a,
                    avoided=mat[1, 0] + mat[1, 2],
                    added=mat[0, 1] + mat[2, 1],
                    **{
                        r + c: mat[i, j]
                        for i, r in enumerate("SCT")
                        for j, c in enumerate("SCT")
                    },
                )
            )
        if a == "A0":
            continue
        diff = {
            k: (d[a] == i).astype(float) - (d["A0"] == i)
            for i, k in enumerate(["success", "collision", "timeout"])
        }
        if a in ARMS:
            for k in ["peer", "fixed", "moving"]:
                diff[k] = d[a + "_" + k].astype(float) - d["A0_" + k]
        z = (
            np.stack(list(diff.values()), 1)[np.argsort(ids)]
            .reshape(n, -1, len(diff))
            .mean(1)
            * 100
        )
        bounds = np.percentile(draws(n) @ z, [2.5, 97.5], 0)
        for j, k in enumerate(diff):
            ci.append(
                dict(
                    group=group,
                    arm=a,
                    metric=k,
                    diff=z[:, j].mean(),
                    lo=bounds[0, j],
                    hi=bounds[1, j],
                )
            )
    return rows, pairs, ci


def build():
    all_data = {b: extract(b) for b in blocks()}
    tables = [[], [], []]
    for g, scenes in [
        ("cross", [4]),
        ("swarm", [5]),
        ("normal", [4, 5]),
        ("reverse", [6, 7]),
        ("fixed", [1, 3]),
        ("open", [0, 2]),
    ]:
        for new in [False, True] if 4 in scenes or 5 in scenes else [False]:
            name = ("new_" if new else "") + g
            part = {
                b: d
                for b, d in all_data.items()
                if b[2] in scenes and (b[0] in FRESH) == new
            }
            stats = summarize(name, part)
            for t, r in zip(tables, stats):
                t.extend(r)
            print(
                name,
                [
                    (r["arm"], r["success"], r["collision"], r["timeout"])
                    for r in stats[0]
                    if r["seed"] == "all"
                ],
                flush=True,
            )
    for name, t in zip(["results", "pairs", "intervals"], tables):
        write(name, t)
    episodes = [
        dict(
            bank=b[0],
            seed=b[1],
            scene=b[2],
            map=i,
            **{k: int(x[i]) for k, x in d.items()},
        )
        for b, d in all_data.items()
        for i in range(256)
    ]
    write("episodes", episodes)
    oldrows = [
        r
        for r in old.read("episodes")
        if r["mode"] == "matched" and r["group"] == "normal"
    ]
    subset = {
        k: []
        for k in ["early_failure", "extra_failure", "lost_success", "success_at_risk"]
    }
    for r in oldrows:
        b = tuple(int(r[k]) for k in ("bank", "seed", "scene"))
        i = int(r["map"])
        d = all_data[b]
        p, q = int(r["C1_shadow_lead"]), int(r["C2_shadow_lead"])
        assert d["A0"][i] == int(r["C2_outcome"])
        for k, m in [
            ("early_failure", q > p >= 0),
            ("extra_failure", q >= 0 > p),
            ("lost_success", r["C1_outcome"] == "0"),
            ("success_at_risk", True),
        ]:
            if m and d["A0"][i] == (0 if k == "success_at_risk" else 1):
                subset[k].append({a: d[a][i] for a in [*ARMS, "A2", "best"]})
    assert [len(v) for v in subset.values()] == [187, 298, 61, 3312]
    write(
        "cases",
        [
            dict(
                case=k,
                arm=a,
                n=len(v),
                success=sum(r[a] == 0 for r in v),
                collision=sum(r[a] == 1 for r in v),
                timeout=sum(r[a] == 2 for r in v),
            )
            for k, v in subset.items()
            for a in v[0]
        ],
    )


if __name__ == "__main__":
    build()
