"""Descriptive event-rank audit of existing round 18 scores. No model or simulator."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/18_环境记忆更新规则"
OUT = ROOT / "补充诊断"
BANKS = tuple(range(180201, 180206))
BUDGETS = (1, 2, 5, 10, 20)


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def group(seed, scene, omit=None):
    blocks = []
    names = ()
    for bank in BANKS:
        if bank == omit:
            continue
        job = (bank, seed, scene)
        with np.load(ROOT / "scores" / ("%d-%d-%d.npz" % job)) as src:
            assert tuple(src["job"]) == job
            arms = tuple(a for a in src["arms"] if a != "oracle")
            assert arms[0] == "E0" and arms == tuple(src["arms"][: len(arms)])
            if blocks:
                assert arms == names
            names = arms
            blocks.append(
                (
                    src["safe"][:, : len(arms)],
                    src["events"][:, :, : len(arms)],
                    src["times"],
                )
            )
    return names, *[np.concatenate(x) for x in zip(*blocks)]


def ranked(safe, events, ks):
    """At most k safe peaks may rank as high as a positive frame. Never split ties."""
    desc = -np.sort(-safe, axis=0)
    ahead = np.stack(
        [
            np.searchsorted(-col, -events[:, :, j], side="right")
            for j, col in enumerate(desc.T)
        ],
        axis=-1,
    )
    for label, k in ks:
        while k and np.any(desc[k - 1] == desc[k]):
            k -= 1
        match = ahead <= k
        # Independently verify the rank comparison using the strict order statistic.
        assert np.all((safe > desc[k]).sum(0) == k)
        assert np.array_equal(match, events > desc[k])
        yield label, np.full(len(desc.T), k), match


def summarize(seed, scene, omit, locked, original):
    arms, safe, events, times = group(seed, scene, omit)
    cuts = np.array([locked[str(seed)]["cuts"][a] for a in arms])
    fp = (safe > cuts).sum(0)
    modes = [("frozen", fp, events > cuts)]
    ks = [(str(p), len(safe) * p // 100) for p in BUDGETS]
    ks.append(("E0_count", int(fp[0])))
    if omit:
        modes = []
        ks = [("5", len(safe) * 5 // 100)]
    modes.extend(ranked(safe, events, ks))
    for label, count, fire in modes:
        hit = fire.any(1)
        ms = np.where(fire, times[:, :, None], 0).max(1)
        paired = hit & hit[:, :1]
        delta = ms - ms[:, :1]
        common = (delta * paired).mean(0)
        extra = (ms * ~hit[:, :1]).mean(0)
        lost = (ms[:, :1] * ~hit).mean(0)
        np.testing.assert_allclose(common + extra - lost, delta.mean(0), atol=1e-10)
        for j, a in enumerate(arms):
            if label == "frozen":
                ref = original[scene, seed, a]
                assert (
                    int(ref["fp"]) == count[j]
                    and int(ref["misses"]) == (~hit[:, j]).sum()
                )
                assert abs(float(ref["lead_ms"]) - ms[:, j].mean()) < 1e-8
            yield dict(
                scene=scene,
                seed=seed,
                omit=omit or "",
                budget=label,
                arm=a,
                safe=len(safe),
                fp=int(count[j]),
                fpr_pct=100 * count[j] / len(safe),
                contacts=len(hit),
                misses=int((~hit[:, j]).sum()),
                lead_ms=ms[:, j].mean(),
                delta_ms=delta[:, j].mean(),
                common_ms=common[j],
                added_ms=extra[j],
                lost_ms=lost[j],
                added=int((hit[:, j] & ~hit[:, 0]).sum()),
                lost=int((~hit[:, j] & hit[:, 0]).sum()),
                **{
                    f"by_step_{i + 1}_pct": 100 * fire[:, : i + 1, j].any(1).mean()
                    for i in range(5)
                },
            )


def aggregate(rows):
    groups = {}
    for r in rows:
        key = r["scene"], r["omit"], r["budget"], r["arm"]
        groups.setdefault(key, []).append(r)
    for (scene, omit, budget, arm), entries in groups.items():
        assert [r["seed"] for r in entries] == [0, 1, 2]
        out = dict(scene=scene, omit=omit, budget=budget, arm=arm)
        for k in entries[0]:
            if k in out or k == "seed":
                continue
            op = (
                sum
                if k in ("safe", "contacts", "fp", "misses", "added", "lost")
                else np.mean
            )
            out[k] = op([r[k] for r in entries])
        yield out


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager

    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=path).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), layout="constrained")
    for name, color in zip(
        ("E0", "E1", "E2", "R0", "M0_1"),
        ("#56626a", "#7655a2", "#00836b", "#2a63a1", "#c64b2b"),
    ):
        points = [
            r
            for r in rows
            if r["scene"] == 6
            and not r["omit"]
            and r["arm"] == name
            and r["budget"].isnumeric()
        ]
        for ax, values in zip(
            axes,
            (
                [r["delta_ms"] for r in points],
                [100 - r["by_step_5_pct"] for r in points],
            ),
        ):
            ax.plot(
                [r["fpr_pct"] for r in points],
                values,
                marker="o",
                lw=2,
                color=color,
                label=name,
            )
    for ax, title in zip(axes, ("相对 E0 的提前量变化（毫秒）", "漏报率（%）")):
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS, [str(n) for n in BUDGETS])
        ax.minorticks_off()
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("安全接近事件误报率（%，对数刻度）")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, fontsize=9)
    fig.suptitle("第 18 轮  ·  交叉反向场景，同误报数下的事后比较", weight="bold")
    fig.savefig(OUT / "等误报复核.png", dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    locked = json.loads((ROOT / "selection.json").read_text())["calibration"]
    with (ROOT / "tables/offline_lead.csv").open(encoding="utf-8-sig") as f:
        original = {
            (int(r["scene"]), int(r["seed"]), r["arm"]): r
            for r in csv.DictReader(f)
            if r["split"] == "test"
        }
    rows = [
        r
        for scene in (6, 7, 4, 5)
        for omit in ((None, *BANKS) if scene == 6 else (None,))
        for s in range(3)
        for r in summarize(s, scene, omit, locked, original)
    ]
    results = list(aggregate(rows))
    write("逐种子复核.csv", rows)
    write("等误报汇总.csv", results)
    plot(results)
    print("Verified frozen alarms and exact matched counts. All clocks reconcile.")


if __name__ == "__main__":
    main()
