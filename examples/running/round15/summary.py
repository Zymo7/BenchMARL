"""Paired estimates. Preserve all layouts and seeds of each paired map index."""

import csv
from functools import lru_cache
import json
import numpy as np
import torch
from .maps import ROOT, GROUPS, NAMES, maps, digest
from .evaluate import actor_for

ARMS = (*GROUPS, "prefix", "zeroD")
SUBSETS = {
    **{name: [i] for i, name in enumerate(NAMES)},
    "train_types": [0, 1, 2, 3],
    "fixed": [1, 3],
    "moving": [4, 5],
    "six": list(range(6)),
}
TABLE = ROOT / "tables"
LABEL = [
    "空旷交叉换位",
    "静障交叉换位",
    "空旷集群迁移",
    "静障集群迁移",
    "动障交叉换位",
    "动障集群迁移",
    "训练场景四类",
    "静障两类",
    "动障两类",
    "六类等权",
]
DRAWS = (
    np.random.default_rng(15999).multinomial(256, np.full(256, 1 / 256), 10000) / 256
)


def write(name, rows):
    TABLE.mkdir(exist_ok=True)
    with (TABLE / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def raw(g):
    arm = "Lag3D4" if g == "zeroD" else g
    ds = []
    for seed in range(3):
        d = torch.load(
            ROOT / "eval" / f"{g}-{seed}.pt", weights_only=True, map_location="cpu"
        )
        assert d["group"] == g and d["seed"] == seed
        assert d["map_hash"] == digest(maps("test", "cpu"))
        assert d["weights"] == actor_for(arm, seed)[1]
        assert torch.equal(d["hits"], d["gap_type"] <= 0.005)
        assert torch.equal(
            d["outcome"],
            torch.where(d["hits"].any(1), 1, torch.where(d["complete"], 0, 2)),
        )
        assert torch.equal(d["outcome"] == 1, d["first_time"] > 0)
        assert not d["hits"].reshape(6, 256, 3)[[0, 2], :, 1:].any()
        assert not ((d["peak_force"] > 0) & (d["outcome"] != 1)).any()
        ds.append(d)
    return {
        k: torch.stack([d[k] for d in ds]).numpy().reshape(3, 6, 256, *v.shape[1:])
        for k, v in ds[0].items()
        if torch.is_tensor(v)
    }


@lru_cache(None)
def scores(g):
    d = raw(g)
    out = d["outcome"]
    return dict(
        safe=out == 0,
        hit=out == 1,
        timeout=out == 2,
        peer=d["hits"][..., 0],
        large=d["hits"][..., 1],
        small=d["hits"][..., 2],
        overlap=d["gap"] < 0,
        force=d["peak_force"] > 0,
        first_peer=d["first"][..., 0],
        first_large=d["first"][..., 1],
        first_small=d["first"][..., 2],
    )


def stats(diff):
    pp = 100 * diff.mean(axis=1)
    lo, hi = np.percentile(DRAWS @ pp.mean(0), [2.5, 97.5])
    return dict(
        pp=pp.mean(), lo=lo, hi=hi, **{f"seed{i}": v for i, v in enumerate(pp.mean(1))}
    )


def compare(a, b, sc, other=None):
    ix = SUBSETS[sc]
    iy = SUBSETS[other] if other else ix
    row = dict(before=a, after=b, scene=sc, target=other or sc, n=3 * 256 * len(ix))
    for k in scores(a):
        x, y = scores(a)[k][:, ix], scores(b)[k][:, iy]
        row.update(
            {
                k + "_before": x.sum(),
                k + "_after": y.sum(),
                k + "_removed": (x & ~y).sum(),
                k + "_added": (~x & y).sum(),
            }
        )
        row.update({k + "_" + key: v for key, v in stats(y.astype(float) - x).items()})
    for k, dest in (("safe", "hit"), ("hit", "safe")):
        row[k + "_to_" + dest] = (scores(a)[k][:, ix] & scores(b)[dest][:, iy]).sum()
    return row


def impact(g, k):
    x = scores(g)[k].astype(float)
    return x[:, [4, 5]] - x[:, [1, 3]]


def training():
    status = []
    for g in GROUPS:
        for seed in range(3):
            p = ROOT / "runs" / f"{g}-{seed}"
            log = read(p / "train.csv")
            meta = json.loads((p / "settings.json").read_text())
            assert [int(x["batch"]) for x in log] == list(range(meta["start"] + 1, 734))
            assert meta["frames"] == 3002368 and meta["reward"] == "R00"
            assert np.isfinite(np.array([list(x.values()) for x in log], float)).all()
            val = read(p / "val.csv")
            model, _ = actor_for(g, seed)
            norm = float(model.banks["E"].D.detach().norm()) if g == "Lag3D4" else 0
            for d in val:
                status.append(
                    dict(
                        group=g,
                        seed=seed,
                        params=meta["params"],
                        final_D_norm=norm,
                        batch=int(d["batch"]),
                        **{
                            k: sum(int(d[n + "_" + k]) for n in NAMES[:4]) / 128 * 100
                            for k in ("safe", "hit", "timeout")
                        },
                    )
                )
    write("validation", status)


def build():
    training()
    totals = []
    for g in ARMS:
        d = raw(g)
        for (sc, ix), label in zip(SUBSETS.items(), LABEL):
            for i in ["all", 0, 1, 2]:
                subset = slice(None) if i == "all" else slice(i, i + 1)
                row = dict(
                    group=g,
                    scene=sc,
                    label=label,
                    seed=i,
                    n=d["outcome"][subset][:, ix].size,
                )
                for k, v in scores(g).items():
                    y = v[subset][:, ix]
                    row[k + "_n"] = y.sum()
                    row[k] = y.mean() * 100
                good = d["outcome"][subset][:, ix] == 0
                for k in ("duration", "path"):
                    row[k + "_success"] = d[k][subset][:, ix][good].mean()
                totals.append(row)
    write("outcomes", totals)
    write(
        "motion",
        [
            compare(g, g, a, b)
            for g in ARMS
            for a, b in (
                ("cross_fixed", "cross_moving"),
                ("swarm_fixed", "swarm_moving"),
                ("fixed", "moving"),
            )
        ],
    )
    pairs = [
        ("R00", "Lag3"),
        ("R00", "Lag3D4"),
        ("Lag3", "Lag3D4"),
        ("prefix", "Lag3"),
        ("prefix", "Lag3D4"),
        ("zeroD", "Lag3D4"),
    ]
    write("paired", [compare(a, b, sc) for a, b in pairs for sc in SUBSETS])
    write(
        "interaction",
        [
            dict(before=a, after=b, metric=k, **stats(impact(b, k) - impact(a, k)))
            for a, b in pairs
            for k in ("safe", "hit", "small", "overlap")
        ],
    )
    outcomes = [
        dict(
            seed=i,
            scene=sc,
            map=j,
            **{g: int(raw(g)["outcome"][i, s, j]) for g in ARMS},
        )
        for i in range(3)
        for s, sc in enumerate(NAMES)
        for j in range(256)
    ]
    write("maps", outcomes)
    for r in totals:
        if r["seed"] == "all":
            print(
                r["group"],
                r["label"],
                *(round(r[k], 2) for k in ("safe", "hit", "timeout", "small", "peer")),
            )


if __name__ == "__main__":
    build()
