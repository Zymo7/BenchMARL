"""Reproduce the signal timing and budget figures from the event tables."""

import numpy as np
from ..round14.figures import plt, INK, MUTE, GREEN, BLUE, ORANGE, PURPLE, GRID, header
from .events import read
from .replay import ROOT

F = ROOT / "figures"


def save(fig, name):
    F.mkdir(exist_ok=True)
    fig.savefig(
        F / (name + ".png"),
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.22,
    )
    plt.close(fig)


def compare():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.8, 6.5))
    fig.subplots_adjust(left=0.135, right=0.975, top=0.765, bottom=0.25, wspace=0.32)
    header(
        fig,
        "同样的误报次数下，HAN 能多留出多少时间？",
        "常规动障  ·  2,784 次首次动障接触，24,295 次安全接近，各模型均误报 1,213 次。三个种子等权。",
    )
    x = {
        r["arm"]: r
        for r in read("outcomes")
        if (r["group"], r["method"], r["pct"], r["seed"], r["subset"])
        == ("normal", "matched", "5", "all", "moving")
    }
    order = ["E0", "E4", "E1", "recent", "E2"]
    c = a.barh(
        range(5),
        [float(x[m]["lead_ms"]) for m in order],
        color=[MUTE, PURPLE, BLUE, ORANGE, GREEN],
        height=0.57,
    )
    a.bar_label(c, fmt="%.1f", padding=6, color=INK)
    a.set_yticks(
        range(5), ["静态 E0", "等参静态 E4", "Lag3 E1", "仅最近写入", "完整赫布 E2"]
    )
    a.invert_yaxis()
    a.set_xlim(0, 215)
    a.set_xlabel("首次报警至接触的时间（毫秒，漏报计零）")
    a.set_title("每次首撞平均可用时间", loc="left")
    a.grid(axis="x", color=GRID)
    groups = [
        r for r in read("margin") if r["group"] == "normal" and r["seed"] == "all"
    ]
    u = np.arange(4)
    for j, (name, col) in enumerate([("E0", MUTE), ("E2", GREEN)]):
        vals = [float(r[name]) for r in groups]
        bars = b.bar(
            u + (j - 0.5) * 0.39,
            vals,
            0.37,
            color=col,
            label=["静态 E0", "完整赫布 E2"][j],
        )
        b.bar_label(bars, fmt="%.1f", padding=4, color=col, fontsize=10.5)
    b.set_xticks(u, ["≥ 100", "≥ 200", "≥ 300", "≥ 400"])
    b.set_xlabel("要求留出的最短时间（毫秒）")
    b.set_ylim(0, 70)
    b.set_title("达到指定提前量的事件比例（%）", loc="left")
    b.legend(loc="upper right", frameon=False)
    b.grid(axis="y", color=GRID)
    for axis in [a, b]:
        axis.set_axisbelow(True)
    fig.text(
        0.055,
        0.094,
        "平均多出的 19.1 毫秒中，12.0 毫秒来自减少漏报，7.1 毫秒来自双方都报警时的时刻变化。",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.055,
        0.04,
        "控制周期 100 毫秒，物理子步 20 毫秒。仅统计接触前五个控制步内的警报，预测器没有改变动作。",
        color=MUTE,
    )
    save(fig, "等误报反应时间")


def budgets():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 6.1))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.75, bottom=0.22, wspace=0.26)
    header(
        fig,
        "预警收益随误报预算和动障运动方式而变",
        "每个误报预算都在同一组安全接近事件上对齐。纵轴为完整赫布 E2 相对静态 E0 的差值。",
    )
    x = {
        (r["group"], r["pct"], r["arm"]): r
        for r in read("outcomes")
        if r["method"] == "matched" and r["seed"] == "all" and r["subset"] == "moving"
    }
    for axis, key, title in [
        (a, "lead_ms", "平均可用时间增加量（毫秒）"),
        (b, "ge300", "至少提前 300 毫秒的覆盖率变化（百分点）"),
    ]:
        axis.grid(color=GRID)
        axis.axhline(0, color=INK, lw=1)
        for g, col, label in [
            ("normal", GREEN, "常规动障"),
            ("reverse", ORANGE, "反向后动障"),
        ]:
            v = [
                float(x[g, p, "E2"][key]) - float(x[g, p, "E0"][key])
                for p in ["1", "2", "5", "10", "20"]
            ]
            axis.plot(range(5), v, color=col, marker="o", label=label, lw=2.5)
        axis.set_title(title, loc="left")
        axis.set_xticks(range(5), ["1%", "2%", "5%", "10%", "20%"])
        axis.set_xlabel("安全接近误报预算")
    a.legend(frameon=False, loc="upper left")
    fig.text(
        0.05,
        0.04,
        "反向组只统计五个预警时刻均在首次可观测反向之后的 1,114 次首撞。两组事件构成不同。",
        color=MUTE,
    )
    save(fig, "误报预算与预警收益")


if __name__ == "__main__":
    compare()
    budgets()
