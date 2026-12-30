"""Plot team outcomes and paired effects of enabling the residual branch."""

import csv

import numpy as np

from .figures import GREEN, ORANGE, BLUE, INK, GRID, MUTE, header, plt
from .evaluate import CONTINUOUS


def read(name):
    with (CONTINUOUS / "tables" / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    folder = CONTINUOUS / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(
        folder / f"{name}.png",
        dpi=150,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)


def motion():
    rows = {
        (r["group"], r["mode"]): r
        for r in read("移动方式对照")
        if r["split"] == "test" and r["layout"] == "moving"
    }
    selection = [
        ("R00", "on"),
        ("HC1", "off"),
        ("HC1", "on"),
        ("HA1", "on"),
        ("HB1", "on"),
        ("Lag3", "on"),
        ("Joint", "on"),
        ("FF0", "on"),
        ("GRU0", "on"),
    ]
    labels = [
        "完整 P3  ·  R00",
        "HC1  ·  关读",
        "HC1  ·  开读",
        "HA1",
        "HB1",
        "Lag3",
        "Joint",
        "FF0",
        "GRU0",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.79, bottom=0.12, wspace=0.10)
    header(
        fig,
        "动障移动时序对团队成绩的影响",
        "运动主测试  /  每行 256 张地图 × 3 个训练种子。空心圆为整步移动，实心圆为子步连续移动。两侧使用相同的子步碰撞判据。",
    )
    axes[0].set_yticks(range(len(labels)), labels)
    for ax, k, title, c in zip(
        axes, ("safe", "hit"), ("安全到达率  (%)", "碰撞率  (%)"), (GREEN, ORANGE)
    ):
        ax.set_title(title, loc="left")
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.axhspan(1.55, 2.45, color="#EDF4FA", zorder=-1)
        span = []
        for i, key in enumerate(selection):
            a, b = [float(rows[key][k + "_pct_" + v]) for v in ("before", "after")]
            span.extend([a, b])
            ax.plot([a, b], [i, i], lw=2, color=c)
            ax.scatter(a, i, facecolor="white", edgecolor=MUTE, s=60, zorder=3)
            ax.scatter(b, i, c=c, s=62, zorder=4)
            for x, tone, side in [
                (a, MUTE, -1 if a < b else 1),
                (b, c, 1 if a < b else -1),
            ]:
                ax.annotate(
                    f"{x:.2f}",
                    (x, i),
                    xytext=(8 * side, 0),
                    textcoords="offset points",
                    ha="left" if side > 0 else "right",
                    va="center",
                    color=tone,
                    fontsize=10.5,
                )
        margin = 0.18 * np.ptp(span)
        ax.set_xlim(min(span) - margin, max(span) + margin)
    fig.text(
        0.055,
        0.035,
        "HC1 关读与冻结的第 512 批 P3 等价。R00 为训练到第 733 批的独立对照。",
        color=MUTE,
    )
    save(fig, "移动方式对照")


def effects():
    rows = {
        (r["group"], r["split"]): r
        for r in read("开关配对")
        if r["motion"] == "continuous" and r["layout"] == "moving"
    }
    names = [
        "HC1",
        "HA0",
        "HA1",
        "HB0",
        "HB1",
        "HC0",
        "Lag3",
        "Joint",
        "FF0",
        "FF1",
        "GRU0",
        "GRU1",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.5), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.965, top=0.80, bottom=0.14, wspace=0.1)
    header(
        fig,
        "子步连续移动  /  开启支路对碰撞率的净影响",
        "运动场景，开读减关读，单位为百分点。点为配对差，横线为按地图聚类的 95% 区间。两套同分布图合并统计，新布局单列。",
    )
    axes[0].set_yticks(range(len(names)), names)
    for ax, k, title in zip(
        axes,
        ("safe", "hit", "dynamic"),
        (
            "安全到达率  ·  右侧更好",
            "团队碰撞率  ·  左侧更好",
            "与动障接触率  ·  左侧更好",
        ),
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK, lw=1.1)
        ax.axhspan(-0.45, 0.45, color="#EDF4FA", zorder=-1)
        ax.axhline(7.5, color=GRID)
        ax.set_ylim(len(names) - 0.5, -0.5)
        for sp, offset, c, label in [
            ("test+confirm", -0.14, BLUE, "主测试 + 同分布复核  (1,536 回合)"),
            ("unseen", 0.14, ORANGE, "新布局  (768 回合)"),
        ]:
            v, lo, hi = np.array(
                [
                    [float(rows[g, sp][k + s]) for g in names]
                    for s in ("_pp", "_lo", "_hi")
                ]
            )
            ax.errorbar(
                v,
                np.arange(len(names)) + offset,
                xerr=[v - lo, hi - v],
                fmt="o",
                capsize=2,
                ms=4.8,
                color=c,
                label=label,
            )
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.22, -0.07), ncol=2, frameon=False
    )
    fig.text(0.68, 0.054, "FF 和 GRU 为非赫布对照。", color=MUTE)
    save(fig, "支路开关效应")


if __name__ == "__main__":
    motion()
    effects()
