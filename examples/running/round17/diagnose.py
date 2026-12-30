"""Timing intervention, matched threat attribution and risk transfer."""

import numpy as np
from .analysis import load_one, first_time, draws, ALL
from .run import blocks, write, read, ARMS, MODES, BANKS


def compose():
    rows = []
    times = []
    types = []
    latency = []
    episodes = read("episodes")
    for mode in MODES:
        e = [r for r in episodes if r["mode"] == mode and r["group"] == "normal"]

        def column(k):
            return np.array([int(r[k]) for r in e])

        def by(k):
            return np.stack([column(a + "_" + k) for a in ALL], 1)

        lead = by("shadow_lead")
        z = by("outcome")
        s = column("seed")
        b = column("bank")
        scene = column("scene")
        idx = column("map")
        id_ = (b - BANKS[0]) * 256 + idx
        base_hit = np.zeros(len(e), bool)
        for block in blocks():
            if block[2] not in (4, 5):
                continue
            mask = (b == block[0]) & (s == block[1]) & (scene == block[2])
            d = load_one(block, "C0", "base")
            movers = d["who"][:, :, 2].any(1)
            base_hit[mask] = movers[idx[mask]]
            assert np.all(d["first_time"][movers] >= 5)
            if mode != "matched":
                continue
            delay = load_one(block, "C2", "delay")
            now = load_one(block, "C2", "matched")
            assert (
                now["threshold"] == delay["threshold"] and now["maps"] == delay["maps"]
            )
            assert now["actor"] == delay["actor"]
            orig = first_time(((now["actions"] & 1) > 0).any(2))
            lag = first_time(((delay["actions"] & 1) > 0).any(2))
            assert not ((lag > 0) & ((orig < 0) | (lag <= orig))).any()
            for i, y in enumerate(delay["outcome"]):
                latency.append(
                    dict(
                        bank=block[0],
                        seed=block[1],
                        scene=block[2],
                        map=i,
                        now=now["outcome"][i],
                        delay=y,
                        alarm=orig[i],
                        delayed_start=lag[i],
                    )
                )
        for j, a in enumerate(ARMS, 1):
            for seed in (0, 1, 2, "all"):
                m = base_hit.copy()
                if seed != "all":
                    m &= s == seed
                t = lead[m, j]
                times.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        arm=a,
                        n=m.sum(),
                        mean_ms=t.clip(0).mean(),
                        detected=(t >= 0).mean() * 100,
                        ge300=(t >= 300).mean() * 100,
                    )
                )
            for obj in ("moving", "fixed", "peer"):
                hit = by(obj)
                for k in [0, 1, 3]:
                    if j == k:
                        continue
                    x = hit[:, k].astype(bool)
                    y = hit[:, j].astype(bool)
                    types.append(
                        dict(
                            mode=mode,
                            ref=ALL[k],
                            arm=a,
                            kind=obj,
                            old=x.sum(),
                            new=y.sum(),
                            removed=(x & ~y).sum(),
                            added=(y & ~x).sum(),
                            net_reduction=x.sum() - y.sum(),
                        )
                    )
        for k in [1, 3]:
            x, y = lead[:, k], lead[:, 2]
            both = (x >= 0) & (y >= 0)
            msk = {
                "earlier": both & (y > x),
                "later": both & (y < x),
                "same": both & (y == x),
                "extra": (x < 0) & (y >= 0),
                "lost": (y < 0) & (x >= 0),
                "missed": (x < 0) & (y < 0),
            }
            for name, m in {
                **{key: mask & base_hit for key, mask in msk.items()},
                "other_first": (z[:, 0] == 1) & ~base_hit,
                "orig_success": z[:, 0] == 0,
                "orig_timeout": z[:, 0] == 2,
            }.items():
                ref = z[m, k]
                han = z[m, 2]
                rows.append(
                    dict(
                        mode=mode,
                        ref=ALL[k],
                        group=name,
                        n=m.sum(),
                        ref_hits=(ref == 1).sum(),
                        han_hits=(han == 1).sum(),
                        net_avoided=(ref == 1).sum() - (han == 1).sum(),
                        net_success=(han == 0).sum() - (ref == 0).sum(),
                        net_timeout=(han == 2).sum() - (ref == 2).sum(),
                    )
                )
        if mode == "matched":
            lm = {
                (r["bank"], r["seed"], r["scene"], r["map"]): r["delay"]
                for r in latency
            }
            other = np.array([lm[key] for key in zip(b, s, scene, idx)])
            lagged = []
            for name, m in [
                ("all", np.ones(len(s), bool)),
                ("cross", scene == 4),
                ("swarm", scene == 5),
                ("first_mover", base_hit),
                ("orig_success", z[:, 0] == 0),
                ("earlier", base_hit & (lead[:, 1] >= 0) & (lead[:, 2] > lead[:, 1])),
                ("only_C2", base_hit & (lead[:, 1] < 0) & (lead[:, 2] >= 0)),
            ]:
                for i, k in enumerate(["success", "collision", "timeout"]):
                    delta = (z[:, 2] == i).astype(float) - (other == i)
                    den = np.bincount(id_, weights=m.astype(float), minlength=1024)
                    num = np.bincount(id_, weights=m * delta, minlength=1024)
                    sim = (draws(1024) @ num) / (draws(1024) @ den) * 100
                    lo, hi = np.percentile(sim, [2.5, 97.5])
                    lagged.append(
                        dict(
                            group=name,
                            metric=k,
                            n=m.sum(),
                            now=(z[m, 2] == i).sum(),
                            delay=(other[m] == i).sum(),
                            diff=100 * delta[m].mean(),
                            lo=lo,
                            hi=hi,
                            immediate_only=(delta[m] > 0).sum(),
                            delay_only=(delta[m] < 0).sum(),
                            **{
                                "seed" + str(j): 100 * delta[m & (s == j)].mean()
                                for j in range(3)
                            },
                        )
                    )
    write("delay_events", latency)
    write("latency", lagged)
    write("sources", rows)
    write("warnings", times)
    write("contacts", types)


if __name__ == "__main__":
    compose()
