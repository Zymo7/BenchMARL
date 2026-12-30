"""Figures for observed team outcomes, with paired reductions and timing."""

import numpy as np
from ..round14.figures import plt, INK, MUTE, GRID, BLUE, GREEN, ORANGE, PURPLE, header
from .run import ROOT, read

ORDER = ["C0", "C1", "C3", "C2"]
LABEL = ["原始 P3", "静态预警", "仅最近写入", "完整 HAN"]
COLORS = [MUTE, BLUE, PURPLE, GREEN]


def save(fig, name):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(
        folder / (name + ".png"),
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor="white",
    )
    plt.close(fig)


def select(table, **keys):
    return [r for r in read(table) if all(r[k] == v for k, v in keys.items())]


def outcomes():
    data = {
        r["arm"]: r
        for r in select("outcomes", group="normal", seed="all", mode="matched")
    }
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1]}
    )
    fig.subplots_adjust(left=0.12, right=0.97, top=0.76, bottom=0.25, wspace=0.2)
    header(
        fig,
        "动障闭环结果  |  同一种减速规则下，预警来源有多重要？",
        "每组 6,144 回合，三种子等权。未干预轨迹上，三种预警方法各误报 1,214 次，安全接近共 24,321 次。",
    )
    for j, (ax, k, title) in enumerate(
        zip(
            axes,
            ["success", "collision", "timeout"],
            ["全员安全到达率（%）", "团队碰撞率（%）", "无碰撞超时率（%）"],
        )
    ):
        v = [float(data[a][k + "_pct"]) for a in ORDER]
        bars = ax.barh(range(4), v, height=0.54, color=COLORS)
        ax.bar_label(bars, fmt="%.2f", color=INK, padding=5)
        ax.set_title(title, loc="left")
        ax.set_yticks(
            range(4),
            [x + "  " + y for x, y in zip(ORDER, LABEL)] if j == 0 else [""] * 4,
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 68 if j < 2 else 2.4)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.115,
        "相对静态预警，完整 HAN 净减少 32 个碰撞回合，增加 30 次成功和 2 次无碰撞超时。",
        fontsize=13,
        color=INK,
    )
    fig.text(
        0.055,
        0.047,
        "同一回合只计一种结局。任何接触优先记为碰撞。超时图采用独立横轴。",
        color=MUTE,
    )
    save(fig, "闭环结局")


def contrast():
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(14.6, 6.5), gridspec_kw={"width_ratios": [1, 1.04]}
    )
    fig.subplots_adjust(left=0.128, right=0.96, top=0.76, bottom=0.24, wspace=0.54)
    header(
        fig,
        "完整 HAN 的增量收益来自哪些回合？",
        "左侧以对照碰撞率减去完整 HAN 的碰撞率，横线为 95% 地图配对区间。右侧按原始 P3 轨迹中的预警时间分组。",
    )
    r = select("intervals", metric="collision", group="normal", arm="C2")
    vals = []
    for j, (ref, mode, label) in enumerate(
        [
            ("C1", "matched", "静态 · 等误报"),
            ("C1", "frozen", "静态 · 冻结阈值"),
            ("C3", "matched", "最近 · 等误报"),
            ("C3", "frozen", "最近 · 冻结阈值"),
        ]
    ):
        d = next(x for x in r if x["ref"] == ref and x["mode"] == mode)
        lo, m, hi = [-float(d[key]) for key in ("hi", "diff", "lo")]
        col = BLUE if j < 2 else PURPLE
        a.errorbar(
            m, j, xerr=[[m - lo], [hi - m]], fmt="o", lw=2.5, color=col, capsize=5
        )
        a.annotate(
            f"{m:+.2f}",
            (m, j),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            color=col,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
        )
        vals.append(label)
    a.set_yticks(range(4), vals)
    a.set_ylim(3.5, -0.6)
    a.set_title("相对两种对照的碰撞率降低（百分点）", loc="left")
    a.axvline(0, color=INK, lw=1, zorder=0)
    a.margins(x=0.17)
    rows = select("sources", mode="matched", ref="C1")
    y = [
        "HAN 更早",
        "同时预警",
        "HAN 更晚",
        "仅 HAN 预警",
        "仅静态预警",
        "都未预警",
        "其他对象首撞",
        "原本成功",
        "原本超时",
    ]
    by_group = {r["group"]: int(r["net_avoided"]) for r in rows}
    x = np.array(
        [
            by_group[k]
            for k in [
                "earlier",
                "same",
                "later",
                "extra",
                "lost",
                "missed",
                "other_first",
                "orig_success",
                "orig_timeout",
            ]
        ]
    )
    bars = b.barh(
        range(len(x)), x, height=0.58, color=[GREEN if z >= 0 else ORANGE for z in x]
    )
    b.bar_label(bars, labels=[f"{v:+d}" if v else "0" for v in x], padding=4)
    b.set_yticks(range(len(y)), y)
    b.invert_yaxis()
    b.axvline(0, c=INK, lw=1)
    b.set_xlim(min(-3, x.min() - 4), x.max() + 5)
    b.set_title("相对静态预警净减少的碰撞回合", loc="left")
    for ax in [a, b]:
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.11,
        "右图前六行只统计原始轨迹首撞涉及动障的回合，后三行补齐其余回合。正数表示碰撞减少。",
        color=INK,
    )
    fig.text(
        0.055,
        0.048,
        "分组记录的是干预前的预警差异。控制器一旦改变动作，后续观测和其他个体的响应都会改变。",
        color=MUTE,
    )
    save(fig, "预警时刻与净收益")


if __name__ == "__main__":
    outcomes()
    contrast()
