"""Paired episode results and timing strata fixed on the unmodified trajectory."""

from functools import lru_cache
from collections import defaultdict
import numpy as np
from .run import file, blocks, group_for, read, write, ARMS, MODES, SCENES, BANKS
from ..round16_5.events import leads

ALL = ("C0", *ARMS)
PAIRS = [
    ("C0", "C1"),
    ("C0", "C2"),
    ("C0", "C3"),
    ("C1", "C2"),
    ("C3", "C2"),
    ("C1", "C3"),
]
METRICS = ("success", "collision", "timeout", "peer", "fixed", "moving")


def first_time(mask):
    return np.where(mask.any(0), mask.argmax(0) + 1, -1)


def load_one(b, a, mode):
    with np.load(file(b) if a == "C0" else file(b, a, mode)) as z:
        d = dict(z)
    assert tuple(d["block"]) == b and d["arm"] == a
    assert np.array_equal(d["outcome"] == 1, d["hits"].any(1))
    assert np.array_equal(d["outcome"] == 1, d["gap"] <= 0.005)
    return d


def warnings(d, cut):
    f = d["first_time"]
    scores = d["scores"]
    active = np.arange(len(scores))[:, None, None] < d["length"][None]
    alerts = (scores > cut) & active[..., None]
    start = first_time(alerts.any(2))
    lead = np.full((len(f), 3), -1)
    target = d["who"][:, :, 2]
    for i in np.where((f >= 5) & target.any(1))[0]:
        agent = target[i] & (d["length"][i] >= f[i])
        hit = alerts[f[i] - 5 : f[i], i][:, agent].any(1)
        lead[i] = np.where(hit, leads(d["first_phase"][i])[:, None], -1).max(0)
    return start, lead


def summarize_block(b, mode, cuts):
    bank, s, scene = b
    label = group_for(scene)
    d = load_one(b, "C0", mode)
    ts = np.array([cuts[label, s, mode, a] for a in ARMS])
    starts, leadtimes = warnings(d, ts)
    out = []
    for j, a in enumerate(ALL):
        z = d if j == 0 else load_one(b, a, mode)
        assert z["maps"] == d["maps"] and z["actor"] == d["actor"]
        actions = z["actions"]
        fired = (actions & 1) > 0
        changed = (actions & 4) > 0
        av = first_time(changed.any(2))
        reported = first_time(fired.any(2))
        if j:
            assert z["threshold"] == ts[j - 1]
            np.testing.assert_array_equal(reported, starts[:, j - 1])
        empty = av < 0
        for key in ["outcome", "first_time", "first_phase", "duration", "hits"]:
            np.testing.assert_array_equal(z[key][empty], d[key][empty])
        for lag in range(1, 5):
            assert not (fired[lag:] & fired[:-lag]).any()
        assert not (changed & ((actions & 2) == 0)).any()
        # All teams remain in the simulation through arrival or timeout.
        t = np.arange(len(actions))[:, None]
        before = (z["first_time"] < 0) | (t < z["first_time"])
        h = z["hits"]
        y = z["outcome"]
        quiet = scene < 4
        orig = d["first_time"]
        out.append(
            dict(
                success=y == 0,
                collision=y == 1,
                timeout=y == 2,
                peer=h[:, 0],
                fixed=h[:, 1] | (h[:, 2] & quiet),
                moving=h[:, 2] & (not quiet),
                changed=av > 0,
                triggered=reported > 0,
                pre_changed=(changed.any(2) & before).any(0),
                starts=fired.sum((0, 2)),
                steps=changed.sum((0, 2)),
                duration=z["duration"],
                outcome=y,
                first=z["first_time"],
                phase=z["first_phase"],
                action=av,
                alarm=reported,
                shadow_lead=leadtimes[:, j - 1]
                if j and not quiet
                else np.full(len(y), -1),
                orig_mover=d["who"][:, :, 2].any(1) & (not quiet),
                prior=(av > 0) & (av <= orig - 5),
                before_hit=(av > 0) & (av <= orig),
            )
        )
    return {k: np.stack([o[k] for o in out], axis=1) for k in out[0]}


@lru_cache(None)
def draws(n):
    return (
        np.random.default_rng(170432)
        .multinomial(n, np.full(n, 1 / n), size=10000)
        .astype(float)
        / n
    )


def summarize(parts, mode, label):
    keys = sorted(parts)
    d = {k: np.concatenate([parts[b][k] for b in keys]) for k in parts[keys[0]]}
    bank, seed, scene = (np.repeat([b[i] for b in keys], 256) for i in range(3))
    ids = np.tile(np.arange(256), len(keys)) + (bank - BANKS[0]) * 256
    n = ids.max() + 1
    assert np.all(np.bincount(ids) == len(ids) // n)
    outcome = []
    pairs = []
    intervals = []
    strata = []
    episodes = []

    def prefix(s):
        return dict(mode=mode, group=label, seed=s)

    for s in (0, 1, 2, "all"):
        mask = (seed == s) if s != "all" else np.ones(len(seed), bool)
        for j, a in enumerate(ALL):
            v = {k: t[mask, j] for k, t in d.items()}
            counts = {k: int(v[k].sum()) for k in METRICS}
            rates = {
                k + "_pct": v[k].mean() * 100
                for k in METRICS + ("triggered", "changed", "pre_changed")
            }
            outcome.append(
                dict(
                    **prefix(s),
                    arm=a,
                    n=mask.sum(),
                    **counts,
                    **rates,
                    avg_starts=v["starts"].mean(),
                    avg_changed_steps=v["steps"].mean(),
                    success_steps=v["duration"][v["success"]].mean(),
                )
            )
        for ref, a in PAIRS:
            i, j = ALL.index(ref), ALL.index(a)
            m = np.bincount(
                3 * d["outcome"][mask, i] + d["outcome"][mask, j], minlength=9
            ).reshape(3, 3)
            trans = {
                x + "_" + y: m[ii, jj]
                for ii, x in enumerate("SCT")
                for jj, y in enumerate("SCT")
            }
            pairs.append(
                dict(
                    **prefix(s),
                    ref=ref,
                    arm=a,
                    n=mask.sum(),
                    **trans,
                    avoided=m[1, 0] + m[1, 2],
                    added=m[0, 1] + m[2, 1],
                    **{
                        k: 100 * (d[k][mask, j].mean() - d[k][mask, i].mean())
                        for k in METRICS
                    },
                )
            )
    # Average each map's layouts and seeds before resampling its paired difference.
    values = np.stack([d[k] for k in METRICS], 2).astype(float)
    by_map = values[np.argsort(ids)].reshape(n, -1, 4, len(METRICS)).mean(1) * 100
    boot = (draws(n) @ by_map.reshape(n, -1)).reshape(-1, 4, len(METRICS))
    for ref, a in PAIRS:
        i, j = ALL.index(ref), ALL.index(a)
        diff = boot[:, j] - boot[:, i]
        bounds = np.percentile(diff, [2.5, 97.5], axis=0)
        for h, k in enumerate(METRICS):
            intervals.append(
                dict(
                    mode=mode,
                    group=label,
                    ref=ref,
                    arm=a,
                    metric=k,
                    diff=(by_map[:, j, h] - by_map[:, i, h]).mean(),
                    lo=bounds[0, h],
                    hi=bounds[1, h],
                )
            )
    if label in SCENES:
        for i in range(len(seed)):
            row = dict(
                mode=mode,
                group=label,
                bank=bank[i],
                seed=seed[i],
                scene=scene[i],
                map=ids[i] % 256,
            )
            for j, a in enumerate(ALL):
                row.update(
                    {
                        a + "_" + k: int(d[k][i, j])
                        for k in [
                            "outcome",
                            "first",
                            "phase",
                            "peer",
                            "fixed",
                            "moving",
                            "alarm",
                            "action",
                            "starts",
                            "steps",
                            "shadow_lead",
                        ]
                    }
                )
            episodes.append(row)
    if label in ("normal", "reverse", "cross", "swarm"):
        hit = d["orig_mover"][:, 0]
        for ref in ["C1", "C3"]:
            i, j = ALL.index(ref), 2
            x, y = d["shadow_lead"][:, i], d["shadow_lead"][:, j]
            both = (x >= 0) & (y >= 0)
            groups = {
                "earlier": both & (y > x),
                "same": both & (y == x),
                "later": both & (y < x),
                "only_C2": (x < 0) & (y >= 0),
                "only_ref": (x >= 0) & (y < 0),
                "neither": (x < 0) & (y < 0),
            }
            for clean in (False, True):
                for key, mask in groups.items():
                    use = hit & mask
                    if clean:
                        use &= ~(d["prior"][:, i] | d["prior"][:, j])
                    if not use.any():
                        continue
                    z = d["outcome"][use]
                    strata.append(
                        dict(
                            mode=mode,
                            group=label,
                            ref=ref,
                            clean=int(clean),
                            stratum=key,
                            n=len(z),
                            ref_success=(z[:, i] == 0).sum(),
                            C2_success=(z[:, j] == 0).sum(),
                            ref_collision=(z[:, i] == 1).sum(),
                            C2_collision=(z[:, j] == 1).sum(),
                            ref_timeout=(z[:, i] == 2).sum(),
                            C2_timeout=(z[:, j] == 2).sum(),
                            saved=((z[:, i] == 1) & (z[:, j] != 1)).sum(),
                            new=((z[:, i] != 1) & (z[:, j] == 1)).sum(),
                            net_success=(z[:, j] == 0).sum() - (z[:, i] == 0).sum(),
                            ref_before=d["before_hit"][use, i].sum(),
                            C2_before=d["before_hit"][use, j].sum(),
                        )
                    )
    return outcome, pairs, intervals, strata, episodes


def build(modes=MODES, normal_only=False):
    cuts = {
        (v["group"], int(v["seed"]), v["mode"], v["arm"]): float(v["cut"])
        for v in read("thresholds")
    }
    tables = defaultdict(list)
    for mode in modes:
        data = {
            b: summarize_block(b, mode, cuts)
            for b in blocks()
            if not normal_only or b[2] in (4, 5)
        }
        for label, scenes in {**SCENES, "cross": (4,), "swarm": (5,)}.items():
            group = {b: d for b, d in data.items() if b[2] in scenes}
            if not group:
                continue
            result = summarize(group, mode, label)
            for name, rows in zip(
                ["outcomes", "paired", "intervals", "timing", "episodes"], result
            ):
                tables[name].extend(rows)
            print(
                mode,
                label,
                [
                    (r["arm"], r["success"], r["collision"], r["timeout"])
                    for r in result[0]
                    if r["seed"] == "all"
                ],
                flush=True,
            )
    if not normal_only:
        for name, rows in tables.items():
            write(name, rows)


if __name__ == "__main__":
    build()
