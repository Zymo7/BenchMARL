"""Map-paired summaries for the round 18 bypass experiment."""

import csv
import json
import sys
from itertools import combinations
import numpy as np
from .closed18 import OUT, TEST, SCENES, ARMS, file, actor_for
from .closed_launch import write, peaks
from ..round16_5.events import leads

ALL = ("C0", *ARMS)
MODES = ("frozen", "matched")


def first(x):
    return np.where(x.any(0), x.argmax(0) + 1, -1)


def data(b, a="C0", mode="base"):
    with np.load(file(b, a, mode)) as f:
        d = dict(f)
    assert tuple(d["block"]) == b and str(d["arm"]) == a and str(d["mode"]) == mode
    y = d["outcome"]
    assert np.array_equal(y == 1, d["first_time"] > 0)
    assert np.array_equal(y == 1, d["who"].any((1, 2)))
    assert np.array_equal(y == 1, d["hits"].any(1))
    assert np.array_equal(y == 1, d["gap"] <= 0.005)
    assert np.all(d["duration"][y == 2] == 200) and np.isfinite(d["travel"]).all()
    assert len(y) == 256 and np.isin(y, [0, 1, 2]).all()
    return d


def extract(b, mode, cuts, hashes, actors):
    bank, s, sc = b
    ref = data(b)
    assert ref["maps"] == hashes[f"{bank}-{sc if sc < 6 else sc - 2}"]
    assert ref["actor"] == actors[s] and not ref["actions"].any()
    t = np.array([cuts[s, sc, a, mode] for a in ARMS])
    alarms = (ref["scores"] > t) & (
        np.arange(200)[:, None, None, None] < ref["length"][None, :, :, None]
    )
    starts = first(alarms.any(2))
    safe = peaks(ref, sc)
    lead = []
    for i, f in enumerate(ref["first_time"]):
        who = ref["who"][i, :, 2] & (ref["length"][i] >= f)
        if f - 5 >= (33 if sc >= 6 else 0) and who.any():
            fired = alarms[f - 5 : f, i][:, who].any(1)
            lead.append(
                np.where(fired, leads(ref["first_phase"][i])[:, None], 0).max(0)
            )
    lead = np.array(lead).reshape(-1, 3)
    diag = np.stack(
        [
            np.full(3, len(safe)),
            (safe > t).sum(0),
            np.full(3, len(lead)),
            (lead == 0).sum(0),
            lead.sum(0),
        ],
        1,
    )
    results = []
    for j, a in enumerate(ALL):
        d = ref if not j else data(b, a, mode)
        assert d["actor"] == ref["actor"] and d["maps"] == ref["maps"]
        action = d["actions"]
        fired = action & 1 != 0
        changed = action & 4 != 0
        assert not (changed & (action & 2 == 0)).any()
        for k in range(1, 5):
            assert not (fired[:-k] & fired[k:]).any()
        start = first(fired.any(2))
        act = first(changed.any(2))
        if j:
            assert float(d["threshold"]) == t[j - 1]
            np.testing.assert_array_equal(start, starts[:, j - 1])
            same = act < 0
            for key in [
                "outcome",
                "first_time",
                "first_phase",
                "hits",
                "duration",
                "travel",
            ]:
                np.testing.assert_array_equal(d[key][same], ref[key][same])
            late = (ref["first_time"] > 0) & ((act < 0) | (act > ref["first_time"]))
            np.testing.assert_array_equal(
                d["first_time"][late], ref["first_time"][late]
            )
        ft = d["first_time"]
        cat = d["who"].any(1)
        y = d["outcome"]
        row = dict(
            y=y,
            first=ft,
            phase=d["first_phase"],
            duration=d["duration"],
            travel=d["travel"],
            first_alarm=start,
            first_action=act,
            triggered=start > 0,
            changed=act > 0,
            starts=fired.sum((0, 2)),
            steps=changed.sum((0, 2)),
            safe=y == 0,
            collision=y == 1,
            timeout=y == 2,
            peer=cat[:, 0],
            fixed=cat[:, 1],
            moving=cat[:, 2],
            multi=cat.sum(1) > 1,
            early_hit=(ft > 0) & (ft <= 32),
            window_hit=(ft > 32) & (ft <= 47),
            late_hit=ft > 47,
            change_pre=(act > 0) & (act <= 32),
        )
        results.append(row)
    return {k: np.stack([r[k] for r in results], 1) for k in results[0]}, diag


def assemble(sc, mode):
    hashes = json.loads((OUT / "maps.json").read_text())
    actors = [actor_for("prefix", s)[1] for s in range(3)]
    with (OUT / "thresholds.csv").open(encoding="utf-8-sig") as f:
        cuts = {
            (int(r["seed"]), int(r["scene"]), r["arm"], r["mode"]): float(
                r["threshold"]
            )
            for r in csv.DictReader(f)
        }
    out = []
    alerts = []
    for b in TEST:
        for s in range(3):
            x, y = extract((b, s, sc), mode, cuts, hashes, actors)
            out.append(x)
            alerts.append(y)
    allrows = {k: np.stack([r[k] for r in out]).reshape(5, 3, 256, 4) for k in out[0]}
    allrows["diag"] = np.stack(alerts).reshape(5, 3, 3, 5)
    np.savez_compressed(OUT / f"episodes-{mode}-{sc}.npz", **allrows)
    print("audited", mode, sc, flush=True)


def summary(d, j):
    ok = d["safe"][..., j]
    n = ok.size
    result = dict(
        n=n,
        safe_steps=d["duration"][..., j][ok].mean(),
        safe_path=d["travel"][..., j][ok].mean(),
    )
    for k in (
        "safe",
        "collision",
        "timeout",
        "peer",
        "fixed",
        "moving",
        "multi",
        "early_hit",
        "window_hit",
        "late_hit",
        "triggered",
        "changed",
        "change_pre",
        "starts",
        "steps",
    ):
        v = d[k][..., j]
        result[k] = int(v.sum())
        result[k + "_avg"] = v.mean() * (1 if k in ("starts", "steps") else 100)
    assert result["safe"] + result["collision"] + result["timeout"] == n
    assert (
        result["early_hit"] + result["window_hit"] + result["late_hit"]
        == result["collision"]
    )
    return result


def paired(d, i, j, w):
    y = d["y"]
    a, b = y[..., i], y[..., j]
    m = np.bincount((a * 3 + b).ravel(), minlength=9).reshape(3, 3)
    res = dict(
        avoided=int(m[1, 0] + m[1, 2]),
        fixed_to_safe=int(m[1, 0]),
        hit_to_timeout=int(m[1, 2]),
        created=int(m[0, 1] + m[2, 1]),
        safe_to_hit=int(m[0, 1]),
        timeout_to_hit=int(m[2, 1]),
        safe_to_timeout=int(m[0, 2]),
        timeout_to_safe=int(m[2, 0]),
    )
    both = (a == 0) & (b == 0)
    res["both_safe"] = int(both.sum())
    for k in ["duration", "travel"]:
        v = d[k]
        res[k + "_diff"] = (v[..., j][both] - v[..., i][both]).mean()
    keys = [
        "safe",
        "collision",
        "timeout",
        "moving",
        "peer",
        "fixed",
        "early_hit",
        "window_hit",
        "late_hit",
        "changed",
    ]
    diff = np.stack([d[k][..., j].astype(float) - d[k][..., i] for k in keys], -1) * 100
    bymap = diff.mean(1).reshape(1280, -1)
    estimate = bymap.mean(0)
    ci = np.percentile(w @ bymap, [2.5, 97.5], axis=0)
    for ix, k in enumerate(keys):
        res[k] = estimate[ix]
        res[k + "_lo"], res[k + "_hi"] = ci[:, ix]
    assert np.isclose(
        (res["created"] - res["avoided"]) * 100 / a.size, res["collision"]
    )
    assert np.isclose(estimate[:3].sum(), 0)
    return res


def tables(groups, prefix=""):
    w = (
        np.random.default_rng(18408)
        .multinomial(256, [1 / 256] * 256, size=(10000, 5))
        .reshape(10000, -1)
        .astype(float)
        / 1280
    )
    scores = []
    pairs = []
    seed = []
    banks = []
    diags = []
    cases = []
    for sc, mode in groups:
        with np.load(OUT / f"episodes-{mode}-{sc}.npz") as f:
            d = dict(f)
        diag = d.pop("diag")
        meta = dict(scene=sc, mode=mode)
        for j, a in enumerate(ALL):
            common = dict(**meta, arm=a)
            scores.append(dict(**common, **summary(d, j)))
            for s in range(3):
                seed.append(
                    dict(
                        **common,
                        seed=s,
                        **summary({k: v[:, s] for k, v in d.items()}, j),
                    )
                )
            for i, b in enumerate(TEST):
                banks.append(
                    dict(
                        **common, bank=b, **summary({k: v[i] for k, v in d.items()}, j)
                    )
                )
            if j:
                vals = diag[:, :, j - 1, :].sum(0)
                safe, fp, n, miss, total = vals.sum(0)
                diags.append(
                    dict(
                        **common,
                        safe=int(safe),
                        fp=int(fp),
                        fpr=100 * np.mean(vals[:, 1] / vals[:, 0]),
                        contacts=int(n),
                        miss=int(miss),
                        lead=np.mean(vals[:, 4] / vals[:, 2]),
                    )
                )
        for i, j in combinations(range(len(ALL)), 2):
            result = paired(d, i, j, w)
            pairs.append(dict(**meta, ref=ALL[i], arm=ALL[j], **result))
        if sc == 6:
            for bi, b in enumerate(TEST):
                for s in range(3):
                    for idx in range(256):
                        case = dict(**meta, bank=b, seed=s, map_index=idx)
                        for j, a in enumerate(ALL):
                            for k in (
                                "y",
                                "first",
                                "first_action",
                                "starts",
                                "duration",
                                "moving",
                                "peer",
                                "fixed",
                            ):
                                case[a + "_" + k] = int(d[k][bi, s, idx, j])
                        cases.append(case)
        print(
            "summary",
            sc,
            mode,
            [
                (a, round(r["safe_avg"], 2), round(r["collision_avg"], 2))
                for a, r in zip(ALL, scores[-4:])
            ],
            flush=True,
        )
    for name, r in [
        ("outcomes", scores),
        ("paired", pairs),
        ("seeds", seed),
        ("banks", banks),
        ("alarms", diags),
        ("main_cases", cases),
    ]:
        if r:
            write(prefix + name, r)


def ready(sc, mode):
    return all(
        file((b, s, sc)).exists()
        and all(file((b, s, sc), a, mode).exists() for a in ARMS)
        for b in TEST
        for s in range(3)
    )


if __name__ == "__main__":
    import time

    groups = [(sc, m) for m in MODES for sc in SCENES]
    if "watch" in sys.argv:
        for sc, m in groups:
            while not ready(sc, m):
                if "Traceback" in (OUT / "test.log").read_text():
                    raise RuntimeError("test subprocess failure")
                time.sleep(5)
            assemble(sc, m)
            if sc == 6 and m == "frozen":
                tables([(sc, m)], "primary_")
    else:
        for sc, m in groups:
            assemble(sc, m)
    tables(groups)
