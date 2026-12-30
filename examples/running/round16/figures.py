"""Plots use the matched data and calibration recorded by score.py."""

import csv
import numpy as np
from ..round14.figures import plt, BLUE, GREEN, ORANGE, INK, MUTE, GRID, PURPLE, header
from .analysis import ROOT, ARMS, read, directory

COLORS = [MUTE, BLUE, GREEN, PURPLE, ORANGE]
NAMES = ["E0  静态", "E1  Lag3", "E2  误差赫布", "E3  GRU", "E4  等参静态"]


def save(fig, name):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(
        folder / f"{name}.png",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.2,
        facecolor="white",
    )
    plt.close(fig)


def predictions():
    rows = {
        (r["arm"], r["h"]): r
        for r in read("outcomes")
        if r["seed"] == "all" and r["group"] == "moving"
    }
    pairs = {
        r["arm"]: r
        for r in read("paired")
        if r["group"] == "moving" and r["metric"] == "gap" and r["reference"] == "E0"
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6.3), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    fig.subplots_adjust(left=0.14, right=0.965, wspace=0.4, top=0.76, bottom=0.20)
    header(
        fig,
        "动障接近时，记忆能否改善三步安全间隙预测？",
        "动障角频率超出训练范围  /  三个种子等权。误差越小越好。相对改善大于零表示优于同一静态预测器。",
    )
    a, b = axes
    a.set_title("三步最小间隙平均绝对误差", loc="left")
    a.set_yticks(range(5), NAMES)
    a.set_ylim(4.5, -0.5)
    vals = [float(rows[g, "3"]["gap"]) for g in ARMS]
    bars = a.barh(range(5), vals, color=COLORS, height=0.55)
    a.set_xlim(0, max(vals) * 1.33)
    a.bar_label(bars, fmt="%.6f", padding=5, color=INK)
    a.set_xlabel("仿真长度单位")
    b.set_title("相对 E0 的误差降低率  (%)", loc="left")
    b.set_yticks(range(4), NAMES[1:])
    b.set_ylim(3.5, -0.5)
    b.axvline(0, color=INK, lw=1.1)
    for j, g in enumerate(ARMS[1:]):
        lo, m, hi = [float(pairs[g][key]) for key in ("lo", "estimate", "hi")]
        b.errorbar(
            m,
            j,
            xerr=[[m - lo], [hi - m]],
            color=COLORS[j + 1],
            fmt="o",
            ms=7,
            capsize=4,
            lw=2,
        )
        b.annotate(
            f"{m:+.2f}%",
            (m, j),
            xytext=(0, 13),
            textcoords="offset points",
            ha="left" if m < 1 else "center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            color=COLORS[j + 1],
        )
    b.margins(x=0.19)
    b.set_xlabel("点为估计值，横线为地图配对 95% 区间")
    for ax in axes:
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.034,
        "预设标准为 E2 相对 E0 至少降低 15%。图中横轴按实测范围绘制。",
        color=MUTE,
    )
    save(fig, "动障三步误差")


def validation():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(left=0.10, right=0.96, wspace=0.28, top=0.76, bottom=0.22)
    header(
        fig,
        "近障验证误差随训练的变化",
        "左侧先训练共享预测头，右侧冻结各自最好的静态预测头，训练附加支路。每个种子按验证误差单独选取检查点。",
    )
    for arm, c, label in zip(ARMS, COLORS, NAMES):
        vals = []
        for seed in range(3):
            with (directory(arm, seed) / "curve.csv").open() as f:
                vals.append([float(r["val_gap3"]) for r in csv.DictReader(f)])
        axis = axes[0 if arm == "E0" else 1]
        axis.plot(
            range(1, 11), np.mean(vals, 0), color=c, label=label, marker="o", ms=4
        )
        if arm == "E0":
            axes[1].axhline(np.min(vals, 1).mean(), color=c, ls="--", label="冻结 E0")
    for a, t in zip(axes, ["静态预测器", "附加支路"]):
        a.set_title(t, loc="left")
        a.grid(color=GRID)
        a.set_ylabel("三步间隙 MAE")
        a.set_xlabel("训练轮次")
        a.set_xticks(range(1, 11))
    axes[1].legend(
        loc="upper right", bbox_to_anchor=(1.01, -0.17), frameon=False, ncol=5
    )
    save(fig, "验证收敛")


def reversal():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(left=0.10, right=0.96, wspace=0.29, top=0.76, bottom=0.23)
    header(
        fig,
        "动障反向后的预测变化",
        "反向时已接近动障的同图个体，每步只统计两条轨迹中均仍有效的样本。随时间推移，纳入的个体会变化。",
    )
    for arm, c, label in zip(
        ("E0", "E2"), (MUTE, GREEN), ("静态预测 E0", "误差赫布 E2")
    ):
        rows = [r for r in read("event_curve") if r["arm"] == arm]
        x = [int(r["t"]) * 0.1 for r in rows]
        for k, s, t in [("normal", "--", "常规"), ("reverse", "-", "反向")]:
            axes[0].plot(
                x, [float(r[k]) for r in rows], ls=s, color=c, label=label + " · " + t
            )
        axes[1].plot(x, [float(r["excess"]) for r in rows], color=c, label=label)
    for a, t in zip(axes, ["三步最小间隙 MAE", "反向 MAE 减常规 MAE"]):
        a.grid(color=GRID)
        a.axvline(0, c=INK, lw=1)
        a.set_xlabel("相对反向时刻（秒）")
        a.set_title(t, loc="left")
    axes[1].axhline(0, c=INK, lw=1)
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.1, -0.19), ncol=4, frameon=False
    )
    save(fig, "反向响应")


if __name__ == "__main__":
    predictions()
    reversal()
    validation()
