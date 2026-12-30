"""Paired summaries on the locked models. Seed-balanced ratios, map-level draws."""

import csv
import json

import numpy as np

from .model import ARMS
from .offline import CAL, LOCK, NAMES, STAT, TEST, WINDOWS, names, retrieve
from .verify import TABLE, samples


def save(name, rows):
    with (TABLE / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read_table(name):
    with (TABLE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_stats(row, stats, window):
    d = dict(zip(STAT, stats))
    hist = np.array([d["e_bin" + str(i)] for i in range(201)]).cumsum()

    def q(p):
        return np.searchsorted(hist, p * hist[-1]) / 100 if hist[-1] else np.nan

    n = max(1, d["n"])
    opened = max(1, d["open"])
    return dict(
        **row,
        window=window,
        agents=int(d["n"]),
        open_pct=100 * d["open"] / n / 8,
        mean_g=d["weight"] / n / 8,
        abs_e=d["abs_e"] / opened,
        e50=q(0.5),
        e75=q(0.75),
        e90=q(0.9),
        abs_eta=d["eta"] / opened,
        mean_lam=d["lam"] / n / 8,
        W_norm=d["norm"] / n,
        eff_rank=d["rank"] / max(1, d["nrank"]),
        rank_n=int(d["nrank"]),
        cos31=d["cos"] / d["ncos"] if d["ncos"] else np.nan,
        **{f"sector{i}": int(d[f"sector{i}"]) for i in range(8)},
    )


def paired(rows, scene, draw, selected):
    # Array of S x (B*256) x (model sums + sample count)
    arrays = []
    for seed in range(3):
        blocks = rows[seed]
        parts = [np.column_stack((r["errors"][: len(NAMES)].T, r["n"])) for r in blocks]
        arrays.append(np.concatenate(parts))
    a = np.stack(arrays)
    point = a.sum(1)
    per = point[:, :-1] / point[:, -1:]
    boot = np.stack([draw @ z for z in a])
    avg = (boot[:, :, :-1] / boot[:, :, -1:]).mean(0)
    result = []
    for ref in ("E0", "R0"):
        j = NAMES.index(ref)
        for k, arm in enumerate(NAMES):
            sample = 100 * (1 - avg[:, k] / avg[:, j])
            ci = np.percentile(sample, [2.5, 97.5])
            delta = 100 * (1 - per[:, k] / per[:, j])
            result.append(
                dict(
                    scene=scene,
                    arm=arm,
                    reference=ref,
                    mae=per[:, k].mean(),
                    gain=100 * (1 - per[:, k].mean() / per[:, j].mean()),
                    lo=ci[0],
                    hi=ci[1],
                    seed0=delta[0],
                    seed1=delta[1],
                    seed2=delta[2],
                )
            )
    if scene == 6:
        k = NAMES.index(selected)
        save(
            "per_map",
            [
                dict(
                    bank=bank,
                    map=i,
                    seed=s,
                    n=int(r["n"][i]),
                    E0=r["errors"][0, i],
                    selected=r["errors"][k, i],
                    difference=r["errors"][k, i] - r["errors"][0, i],
                )
                for s, blocks in enumerate(rows)
                for bank, r in zip(TEST, blocks)
                for i in range(256)
            ],
        )
    return result, 100 * (1 - avg / avg[:, :1])


def summarize():
    locked = json.loads(LOCK.read_text())
    best = locked["selected"]["best"]
    mae, warning, stats, curves, comparison, events, lead_ci = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    draws = samples(len(TEST))
    sensitivity = {}
    for split, banks in [("cal", CAL), ("test", TEST)]:
        for scene in (6, 7, 4, 5):
            rows = [[retrieve((b, s, scene)) for b in banks] for s in range(3)]
            if split == "test":
                res, sensitivity[scene] = paired(rows, scene, draws, best)
                comparison.extend(res)
            lead_samples = []
            lead_points = []
            for seed, blocks in enumerate(rows):
                header = dict(split=split, scene=scene, seed=seed)
                sums = sum(r["totals"] for r in blocks)
                counts = sum(r["counts"] for r in blocks)
                curves_sum = sum(r["curves"] for r in blocks)
                curve_n = sum(r["nc"] for r in blocks)
                cuts = np.array(
                    [locked["calibration"][str(seed)]["cuts"][a] for a in names(seed)]
                )
                safe = np.concatenate([r["safe"] for r in blocks])
                scores = np.concatenate([r["events"] for r in blocks])
                times = np.concatenate([r["times"] for r in blocks])
                ids = np.concatenate([r["ids"] for r in blocks])
                bankidx = np.repeat(
                    np.arange(len(banks)), [len(r["ids"]) for r in blocks]
                )
                ms = np.where(scores > cuts, times[..., None], 0).max(1)
                if split == "test":
                    ids_flat = bankidx * 256 + ids[:, 0]
                    w = draws[:, ids_flat]
                    lead_samples.append(
                        (w @ ms[:, : len(NAMES)])
                        / np.maximum(1, w.sum(1, keepdims=True))
                    )
                    lead_points.append(ms[:, : len(NAMES)].mean(0))
                    j = NAMES.index(best)
                    for i, (mid, f, ph, who) in enumerate(ids):
                        events.append(
                            dict(
                                **header,
                                bank=banks[bankidx[i]],
                                map=mid,
                                first=f,
                                phase=ph,
                                agents=who,
                                E0_ms=ms[i, 0],
                                best_ms=ms[i, j],
                                diff_ms=ms[i, j] - ms[i, 0],
                                E0_scores=" ".join(f"{v:.5f}" for v in scores[i, :, 0]),
                                best_scores=" ".join(
                                    f"{v:.5f}" for v in scores[i, :, j]
                                ),
                            )
                        )
                for j, arm in enumerate(names(seed)):
                    row = dict(**header, arm=arm)
                    for g, group in enumerate(("blocker", "all")):
                        for wi, window in enumerate(WINDOWS):
                            for hidx, h in enumerate((1, 3, 5)):
                                n = counts[g, wi, hidx]
                                base = sums[0, g, wi, hidx]
                                err = sums[j, g, wi, hidx]
                                mae.append(
                                    dict(
                                        **row,
                                        group=group,
                                        window=window,
                                        h=h,
                                        n=int(n),
                                        mae=err / n,
                                        gain=100 * (1 - err / base),
                                    )
                                )
                    for i, n in enumerate(curve_n):
                        curves.append(
                            dict(
                                **row,
                                offset=i - 10,
                                n=int(n),
                                mae=curves_sum[j, i] / n if n else np.nan,
                            )
                        )
                    warning.append(
                        dict(
                            **row,
                            budget_pct=5,
                            threshold=cuts[j],
                            safe=len(safe),
                            fp=int((safe[:, j] > cuts[j]).sum()),
                            fpr_pct=100 * (safe[:, j] > cuts[j]).mean(),
                            events=len(ms),
                            lead_ms=ms[:, j].mean(),
                            diff_ms=(ms[:, j] - ms[:, 0]).mean(),
                            earlier=int((ms[:, j] > ms[:, 0]).sum()),
                            later=int((ms[:, j] < ms[:, 0]).sum()),
                            misses=int((scores[:, :, j] <= cuts[j]).all(1).sum()),
                        )
                    )
                if scene >= 6:
                    traces = sum(r["stats"] for r in blocks)
                    for j, arm in enumerate(ARMS):
                        row = dict(**header, arm=arm)
                        for window, (lo, hi) in WINDOWS.items():
                            if window != "full":
                                stats.append(
                                    write_stats(
                                        row, traces[j, lo - 22 : hi - 22].sum(0), window
                                    )
                                )
                        for t in range(40):
                            stats.append(write_stats(row, traces[j, t], f"t{t - 10}"))
            if split == "test":
                s = np.mean(lead_samples, 0)
                point = np.mean(lead_points, 0)
                for j, arm in enumerate(NAMES):
                    lo, hi = np.percentile(s[:, j] - s[:, 0], [2.5, 97.5])
                    lead_ci.append(
                        dict(
                            scene=scene,
                            arm=arm,
                            lead_ms=point[j],
                            diff_ms=point[j] - point[0],
                            lo=lo,
                            hi=hi,
                        )
                    )
    for name, table in [
        ("offline_mae", mae),
        ("offline_lead", warning),
        ("write_stats", stats),
        ("tick_mae", curves),
        ("paired", comparison),
        ("warning_cases", events),
        ("lead_ci", lead_ci),
    ]:
        save(name, table)
    differences = []
    for sc in (6, 7):
        for j, a in enumerate(NAMES):
            lo, hi = np.percentile(
                sensitivity[sc][:, j] - sensitivity[sc - 2][:, j], [2.5, 97.5]
            )
            gains = [
                next(
                    r["gain"]
                    for r in comparison
                    if r["arm"] == a and r["scene"] == c and r["reference"] == "E0"
                )
                for c in (sc, sc - 2)
            ]
            differences.append(
                dict(
                    scene=sc,
                    arm=a,
                    reverse=gains[0],
                    normal=gains[1],
                    extra_pp=gains[0] - gains[1],
                    lo=lo,
                    hi=hi,
                )
            )
    save("specificity", differences)
    print("All paired summaries saved.")


if __name__ == "__main__":
    summarize()
