"""Paired layouts, static validation, and native VMAS outcomes."""

import numpy as np
from ..round14.figures import plt, BLUE, GREEN, ORANGE, INK, MUTE, GRID, header
from .maps import ROOT, GROUPS, NAMES, maps
from .summary import LABEL, TABLE, read

COLORS = [BLUE, GREEN, ORANGE]
TITLES = ["P3 静态", "Lag3 每步", "Lag3 四步 + D"]


def save(fig, name):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(
        folder / f"{name}.png",
        dpi=145,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.22,
    )
    plt.close(fig)


def layouts():
    m = maps("test", "cpu").numpy().reshape(6, 256, -1)
    idx = 59
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.8))
    fig.subplots_adjust(top=0.82, bottom=0.085, wspace=0.06, hspace=0.21)
    header(
        fig,
        "六类配对场景  /  四个智能体共用同一策略",
        "测试图 59。实心圆为起点，空心圆为目标，细线仅连接起终点。橙色虚线表示小圆障碍的运动范围。",
    )
    for ax, i in zip(axes.flat, [0, 1, 4, 2, 3, 5]):
        x = m[i, idx]
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), aspect="equal", xticks=[], yticks=[])
        ax.set_facecolor("#f3f6fa")
        ax.set_title(LABEL[i], fontsize=12)
        for a, b, c in zip(
            x[1:9].reshape(4, 2),
            x[9:17].reshape(4, 2),
            [BLUE, GREEN, "#824fab", "#bd4470"],
        ):
            ax.plot(*np.stack([a, b]).T, color=c, alpha=0.32, lw=1)
            ax.add_patch(plt.Circle(a, 0.1, color=c))
            ax.add_patch(plt.Circle(b, 0.134, fill=False, ec=c, lw=1.8))
        if i not in (0, 2):
            ax.add_patch(plt.Circle(x[17:19], 0.15, color=INK))
            p = 0.59 * x[27:]
            if i >= 4:
                ax.plot(*np.stack([-p, p]).T, ls="--", color=ORANGE, lw=1.6)
            ax.add_patch(
                plt.Circle(p * np.sin(x[25]), 0.09, color=ORANGE if i >= 4 else INK)
            )
    fig.text(
        0.055,
        0.025,
        "左列与中列用于训练和独立测试，右列仅用于测试。静障图与动障图具有相同的初始几何。",
        color=MUTE,
    )
    save(fig, "六类场景")


def outcomes():
    table = {
        (r["group"], r["scene"]): r
        for r in read(TABLE / "outcomes.csv")
        if r["seed"] == "all"
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.6), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.94, top=0.80, bottom=0.15, wspace=0.2)
    header(
        fig,
        "静态训练后的六类导航测试",
        "各场景 256 张独立测试图 × 3 个训练种子。每个团队全员到达且无碰撞计为成功，无碰撞超时单列在结果表中。",
    )
    order = [0, 1, 4, 2, 3, 5]
    for ax, k, title in zip(
        axes, ["safe", "hit"], ["安全到达率  (%)", "团队碰撞率  (%)"]
    ):
        ax.set_title(title, loc="left")
        ax.set_yticks(range(6), [LABEL[i] for i in order])
        ax.set_ylim(5.5, -0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        for y in [2, 5]:
            ax.axhspan(y - 0.48, y + 0.48, color="#EFF4FA")
        for j, (g, c, label) in enumerate(zip(GROUPS, COLORS, TITLES)):
            values = [float(table[g, NAMES[i]][k]) for i in order]
            bars = ax.barh(
                np.arange(6) + 0.24 * (j - 1), values, height=0.18, color=c, label=label
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=4)
        ax.set_xlim(0, 114 if k == "safe" else ax.get_xlim()[1] * 1.15)
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.23, -0.07), ncol=3, frameon=False
    )
    save(fig, "六类测试")


def trend():
    rows = read(TABLE / "validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.21, wspace=0.23)
    header(
        fig,
        "训练期间的静态验证",
        "每次 128 个静态回合，实线为三种子均值。虚线处共享 P3 训练状态，随后两种 HAN 冻结静态参数。",
    )
    for ax, k, title in zip(axes, ["safe", "hit"], ["安全到达率  (%)", "碰撞率  (%)"]):
        ax.set_title(title, loc="left")
        ax.axvline(512 * 4096 / 1e6, color=MUTE, lw=1, ls="--")
        for g, c, label in zip(GROUPS, COLORS, TITLES):
            v = np.array(
                [
                    [
                        float(r[k])
                        for r in rows
                        if r["group"] == g and int(r["seed"]) == i
                    ]
                    for i in range(3)
                ]
            )
            x = np.array(
                [
                    int(r["batch"])
                    for r in rows
                    if r["group"] == g and int(r["seed"]) == 0
                ]
            )
            if g == "R00":
                shared = v[:, x == 512]
            else:
                x = np.r_[512, x]
                v = np.c_[shared, v]
            ax.plot(x * 4096 / 1e6, v.mean(0), "o-", color=c, label=label, ms=4)
        ax.grid(color=GRID)
        ax.set_xlabel("环境步数（百万）")
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.16, -0.23), ncol=3, frameon=False
    )
    save(fig, "静态验证")


if __name__ == "__main__":
    layouts()
    outcomes()
    trend()
