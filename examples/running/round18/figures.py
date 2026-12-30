"""Render the locked summaries. No result or arm selection is performed here."""

import json

import numpy as np

from ..round14.figures import BLUE, GREEN, GRID, MUTE, ORANGE, PURPLE, plt
from .model import GRID as RATES
from .offline import LOCK
from .summary import read_table
from .verify import ROOT


def finish(fig, name):
    fig.tight_layout(pad=1.4)
    fig.savefig(
        ROOT / "figures" / (name + ".png"),
        dpi=155,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def base(ax, ylabel):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)


def build():
    choice = json.loads(LOCK.read_text())["selected"]
    best = choice["best"]
    p = {
        (r["arm"], r["scene"]): r
        for r in read_table("paired")
        if r["reference"] == "E0"
    }

    def gain(a, sc="6"):
        return float(p[a, sc]["gain"])

    def primary(name):
        return [
            r for r in read_table(name) if r["split"] == "test" and r["scene"] == "6"
        ]

    def mean(rows, field):
        return np.mean([float(r[field]) for r in rows])

    arms = list(dict.fromkeys(["E0", "R0", best, "E2", "D0"]))
    palette = [MUTE, BLUE, GREEN, PURPLE, ORANGE]
    mae = [
        r for r in primary("offline_mae") if r["group"] == "blocker" and r["h"] == "3"
    ]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    wins = ["pre", "early5", "next10", "late"]
    for j, a in enumerate(arms):
        values = [
            mean([r for r in mae if r["window"] == w and r["arm"] == a], "mae")
            for w in wins
        ]
        ax.bar(
            np.arange(4) + (j - (len(arms) - 1) / 2) * 0.15,
            values,
            width=0.14,
            label=a,
            color=palette[j],
        )
    ax.set_xticks(range(4), ["反向前 10 步", "第 0–4 步", "第 5–14 步", "第 15–29 步"])
    ax.legend(ncol=len(arms), frameon=False, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
    ax.set_title("交叉换位 · 近动障三步间隙误差", loc="left")
    base(ax, "平均绝对误差")
    finish(fig, "windows")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, kind, grid in zip(axes, ("M0", "M4"), (RATES, (0.1, 0.3, 0.6))):
        for sc, label, color in [("6", "反向", BLUE), ("4", "无事件", GREEN)]:
            ax.plot(
                np.arange(len(grid)),
                [gain(f"{kind}_{x:g}", sc) for x in grid],
                "-o",
                color=color,
                label=label,
            )
        ax.axhline(gain("R0"), color=ORANGE, ls="--", label="反向 R0")
        ax.axhline(0, color=MUTE, lw=0.8)
        ax.set_xticks(range(len(grid)), [str(x) for x in grid])
        ax.set_xlabel("固定步长 η0" if kind == "M0" else "步长上限 ηmax")
        ax.set_title(kind + " · 主窗口", loc="left")
        base(ax, "相对 E0 误差降低（%）")
        ax.legend(frameon=False, fontsize=9)
    finish(fig, "magnitude")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    tick = read_table("tick_mae")
    for ax, sc in zip(axes, ("6", "4")):
        for j, a in enumerate(arms[:4]):
            data = [
                r
                for r in tick
                if r["scene"] == sc and r["arm"] == a and r["split"] == "test"
            ]
            ax.plot(
                range(-10, 30),
                [
                    mean([r for r in data if int(r["offset"]) == i], "mae")
                    for i in range(-10, 30)
                ],
                color=palette[j],
                label=a,
            )
        ax.axvline(0, color=ORANGE, lw=1, ls="--")
        ax.set_title("反向" if sc == "6" else "同图无事件", loc="left")
        base(ax, "三步间隙平均绝对误差")
        ax.set_xlabel("相对第 32 步的时间（步）")
        ax.legend(ncol=2, frameon=False, fontsize=9)
    finish(fig, "trajectory")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    stats = [r for r in primary("write_stats") if r["window"].startswith("t")]
    for ax, field, label in zip(
        axes,
        ("open_pct", "W_norm", "cos31"),
        ("可写扇区比例（%）", "权重矩阵范数", "与第 31 步权重的余弦相似度"),
    ):
        for j, a in enumerate(dict.fromkeys(["R0", best, "T2", "T5", "T7"])):
            data = [r for r in stats if r["arm"] == a]
            ax.plot(
                range(-10, 30),
                [
                    mean([r for r in data if r["window"] == f"t{i}"], field)
                    for i in range(-10, 30)
                ],
                color=palette[j],
                label=a,
            )
        ax.axvline(0, color=MUTE, ls="--", lw=1)
        base(ax, "")
        ax.set_title(label, loc="left")
        ax.set_xlabel("相对第 32 步的时间（步）")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    finish(fig, "writes")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1))
    lead = {r["arm"]: r for r in read_table("lead_ci") if r["scene"] == "6"}
    groups = list(
        dict.fromkeys([best, "R0", "D0", "D2", "D5", "D8", "M3", "M7", "C_abc", "E2"])
    )
    for ax, is_lead in zip(axes, (False, True)):
        for i, a in enumerate(groups):
            r = lead[a] if is_lead else p[a, "6"]
            v = float(r["diff_ms" if is_lead else "gain"])
            ax.plot(
                [float(r["lo"]), float(r["hi"])],
                [i, i],
                lw=2.2,
                color=GREEN if i == 0 else BLUE,
            )
            ax.scatter([v], [i], s=30, color=GREEN if i == 0 else BLUE)
        ax.set_yticks(range(len(groups)), groups)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTE, lw=0.8)
        ax.axvline(10 if is_lead else 3, color=ORANGE, ls="--", lw=1.1)
        ax.set_title(
            "预警提前量变化（毫秒）" if is_lead else "三步间隙误差降低（%）", loc="left"
        )
        ax.set_xlabel("相对 E0，横线为 95% 配对区间，虚线为门槛")
    finish(fig, "paired")


if __name__ == "__main__":
    build()
