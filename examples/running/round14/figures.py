"""Figures derived from the audit tables. All rates are team outcomes."""

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager, FontProperties

font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fontManager.addfont(font_path)
cjk = FontProperties(fname=font_path).get_name()

ROOT = Path(__file__).resolve().parents[2] / "outputs/HAN研究/14_避障与避碰"
FIG = ROOT / "figures"
BLUE = "#215999"
GREEN = "#007968"
ORANGE = "#C55331"
PURPLE = "#7254A4"
INK = "#173147"
MUTE = "#526778"
GREY = "#9CAFC3"
GRID = "#E1E8EE"
plt.rcParams.update(
    {
        "font.family": cjk,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.unicode_minus": False,
        "axes.labelcolor": MUTE,
        "text.color": INK,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 10,
        "axes.titlesize": 13,
    }
)


def rows(table):
    with (ROOT / "tables" / (table + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def header(fig, title, subtitle):
    fig.text(0.055, 0.947, title, fontsize=20, weight="bold", ha="left")
    fig.text(0.055, 0.903, subtitle, fontsize=11.4, color=MUTE)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(
        FIG / (name + ".png"),
        dpi=140,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor="white",
    )
    plt.close(fig)


def convergence(star):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))
    fig.subplots_adjust(
        left=0.072, right=0.979, top=0.768, bottom=0.116, hspace=0.41, wspace=0.17
    )
    header(
        fig,
        "训练收敛  /  静态能力与快权重分开检验",
        "固定验证集，每个点取 3 个训练种子的均值。纵轴均为团队碰撞率，越低越好。",
    )
    allrows = rows("validation")
    for col, groups in enumerate(
        [["R00", "R10", "R01", "R11"], [star, "HC1", "FF1", "GRU1"]]
    ):
        colors = (
            [BLUE, ORANGE, GREEN, PURPLE] if not col else [BLUE, GREEN, ORANGE, PURPLE]
        )
        labels = (
            ["3 步 · 0.03", "5 步 · 0.03", "3 步 · 0.06", "5 步 · 0.06"]
            if not col
            else ["继续训练 P3", "快权重", "前馈", "GRU"]
        )
        legend = [
            Line2D([0], [0], color=c, lw=2.3, label=g + " " + desc)
            for c, g, desc in zip(colors, groups, labels)
        ]
        axes[0, col].legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.135),
            ncol=2 if not col else 4,
            frameon=False,
            fontsize=9.5,
            handlelength=1.6,
            columnspacing=1.0,
        )
        for ri, (layout, cn) in enumerate(
            [("static", "静态障碍"), ("moving", "运动障碍")]
        ):
            ax = axes[ri, col]
            ax.set_title(
                ("A   奖励对照" if not col else "B   共享第 512 批起点")
                + "   ·   "
                + cn,
                loc="left",
            )
            for g, c in zip(groups, colors):
                data = [
                    x
                    for x in allrows
                    if x["group"] == g and (not col or int(x["batch"]) >= 512)
                ]
                ticks = sorted({int(x["batch"]) for x in data})
                vals = [
                    np.mean(
                        [int(x[layout + "_hit"]) for x in data if int(x["batch"]) == t]
                    )
                    / 64
                    * 100
                    for t in ticks
                ]
                ax.plot(np.array(ticks) * 4096 / 1e6, vals, "o-", lw=2.0, ms=4, color=c)
            ax.set_ylabel("碰撞率（%）")
            ax.set_ylim(bottom=-1, top=max(10, ax.get_ylim()[1] * 1.06))
            ax.grid(axis="y", color=GRID)
            ax.set_axisbelow(True)
            if ri:
                ax.set_xlabel("累计训练环境步（百万）")
    fig.text(
        0.055,
        0.025,
        "阶段 B 仅绘制分支点和后续进度。早期低碰撞率可能伴随大量超时，需结合安全到达率判断。",
        fontsize=10,
        color=MUTE,
    )
    save(fig, "训练收敛")


def performance(star):
    fig, axs = plt.subplots(1, 2, figsize=(14.0, 8.7))
    fig.subplots_adjust(left=0.144, right=0.99, top=0.812, bottom=0.097, wspace=0.092)
    header(
        fig,
        "正式测试  /  到达、碰撞与超时",
        "每个模型、每类场景 768 回合。右侧三列为百分比，三类结局互斥。所有模型使用相同的原生 VMAS 地图。",
    )
    index = {
        (x["group"], x["layout"]): x
        for x in rows("outcomes")
        if x["split"] == "test" and x["mode"] == "on"
    }
    order = [
        "P3old",
        "D",
        "F",
        "R00",
        "R10",
        "R01",
        "R11",
        "prefix",
        "HA0",
        "HA1",
        "HB0",
        "HB1",
        "HC0",
        "HC1",
        "FF0",
        "FF1",
        "GRU0",
        "GRU1",
        "Lag3",
        "Joint",
    ]
    for c, (key, title) in enumerate([("static", "静态障碍"), ("moving", "运动障碍")]):
        ax = axs[c]
        ax.set_title(title, loc="left", pad=16)
        for k, color, tx in zip(
            ["安全", "碰撞", "超时"], [GREEN, ORANGE, MUTE], [111, 128, 144]
        ):
            ax.text(tx, -0.95, k, ha="right", color=color, weight="bold", fontsize=10)
        for i, g in enumerate(order):
            row = index[g, key]
            begin = 0
            if g in (star, "HC1"):
                ax.axhspan(i - 0.46, i + 0.46, color="#E9F2F9", zorder=-2)
            for j, (field, color) in enumerate(
                [("safe", GREEN), ("hit", ORANGE), ("timeout", GREY)]
            ):
                v = float(row[field])
                ax.barh(i, v, left=begin, height=0.57, color=color)
                begin += v
                ax.text(
                    [111, 128, 144][j],
                    i,
                    f"{v:.1f}",
                    ha="right",
                    va="center",
                    color=MUTE if j == 2 else color,
                    fontsize=9.6,
                )
            if c == 0:
                text = {
                    "P3old": "上轮 P3",
                    "prefix": "冻结起点",
                    star: star + "  P3",
                    "HC1": "HC1  主模型",
                }.get(g, g)
                ax.text(
                    -2,
                    i,
                    text,
                    va="center",
                    ha="right",
                    weight="bold" if g in (star, "HC1") else "normal",
                    fontsize=10.2,
                )
        ax.set_xlim(0, 146)
        ax.set_ylim(len(order) - 0.5, -0.58)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        for r in [2.5, 6.5, 7.5, 13.5, 17.5]:
            ax.axhline(r, color=GRID, lw=1)
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(
                (GREEN, ORANGE, GREY), ("全员安全到达", "发生碰撞", "无碰撞超时")
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.51, -0.005),
        frameon=False,
        ncol=3,
    )
    save(fig, "两场景正式测试")


def effects(star):
    data = rows("map_intervals")
    fig, axs = plt.subplots(1, 2, figsize=(13.7, 7.0))
    fig.subplots_adjust(left=0.215, right=0.955, top=0.764, bottom=0.164, wspace=0.21)
    header(
        fig,
        "运动障碍  /  HC1 的净收益",
        "每行都是 HC1 开读减去对应参照。横线为固定三个模型种子后，配对重采样地图得到的 95% 区间。",
    )
    refs = ["HC1", star, "FF1", "GRU1"]
    names = ["同权重关读", star + " 完整 P3", "同规模前馈 FF1", "同规模 GRU1"]
    colors = [GREEN, BLUE, PURPLE]
    for col, (metric, title) in enumerate(
        [("safe", "安全到达率变化  ·  向右更好"), ("hit", "碰撞率变化  ·  向左更好")]
    ):
        ax = axs[col]
        ax.axvline(0, color=INK, lw=1.25)
        ax.set_title(title, loc="left")
        for i, ref in enumerate(refs):
            if not col:
                ax.text(
                    -0.052,
                    3 - i,
                    names[i],
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11.5,
                )
            for j, split in enumerate(("test", "confirm", "unseen")):
                r = next(
                    x
                    for x in data
                    if x["reference"] == ref
                    and x["split"] == split
                    and x["layout"] == "moving"
                    and x["metric"] == metric
                )
                lo, hi, mu = [float(r[k]) for k in ("map_lo", "map_hi", "delta")]
                y = 3 - i + 0.22 * (1 - j)
                ax.plot([lo, hi], [y, y], lw=2.1, color=colors[j])
                ax.scatter(
                    mu, y, color=colors[j], s=39, edgecolor="white", lw=0.65, zorder=4
                )
            if i < 3:
                ax.axhline(2.5 - i, color=GRID)
        ax.set_yticks([])
        ax.set_ylim(-0.45, 3.45)
        ax.grid(axis="x", color=GRID, linestyle=":")
        ax.set_axisbelow(True)
        ax.set_xlabel("差值（百分点）")
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=c, label=desc)
            for c, desc in zip(colors, ["主测试", "同分布复核", "新分布复核"])
        ],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.039),
        frameon=False,
    )
    fig.text(
        0.055,
        0.005,
        "区间反映地图抽样差异。独立训练种子只有 3 个，不能据此推断换一批训练种子后仍有同样收益。",
        fontsize=10,
        color=MUTE,
    )
    save(fig, "快权重配对效应")


if __name__ == "__main__":
    star = json.loads((ROOT / "selection.json").read_text())["selected"]
    convergence(star)
    performance(star)
    effects(star)
