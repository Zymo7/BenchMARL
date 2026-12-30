"""Scientific figure from the paired action-change analysis."""

from ..round14.figures import plt, BLUE, GREEN, ORANGE, MUTE, GRID, INK, header
from .analysis import read, ROOT


def plot():
    groups = ["cross", "new_cross", "swarm", "new_swarm", "reverse", "fixed", "open"]
    labels = [
        "动障交叉",
        "交叉 · 新图",
        "动障迁移",
        "迁移 · 新图",
        "突然反向",
        "静障",
        "空旷",
    ]
    pairs = {
        r["group"]: r for r in read("pairs") if r["seed"] == "all" and r["arm"] == "A1"
    }
    ci = {
        r["group"]: r
        for r in read("intervals")
        if r["arm"] == "A1" and r["metric"] == "collision"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 7))
    fig.subplots_adjust(left=0.12, right=0.965, top=0.76, bottom=0.2, wspace=0.30)
    header(
        fig,
        "同一预警下，加入横向转向能否减少碰撞？",
        "A1 雷达选向与 A0 纯减速逐回合配对。两组首次报警一致，后续均独立闭环。",
    )
    a.set_title("碰撞率变化（百分点，负值表示改善）", loc="left")
    b.set_title("避免与新增的碰撞回合数", loc="left")
    a.axvline(0, color=INK, lw=1)
    for j, g in enumerate(groups):
        lo, m, hi = [float(ci[g][k]) for k in ("lo", "diff", "hi")]
        col = GREEN if hi < 0 else (ORANGE if lo > 0 else BLUE)
        a.errorbar(m, j, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=4, lw=2)
        a.annotate(
            f"{m:+.2f}",
            (m, j),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=col,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
        )
    a.set_yticks(range(len(groups)), labels)
    a.margins(x=0.15)
    for offset, key, label, c in [
        (-0.17, "avoided", "避免", GREEN),
        (0.17, "added", "新增", ORANGE),
    ]:
        bars = b.barh(
            [i + offset for i in range(len(groups))],
            [int(pairs[g][key]) for g in groups],
            height=0.30,
            color=c,
            label=label,
        )
        b.bar_label(bars, color=c, padding=5)
    b.set_yticks([])
    b.margins(x=0.11)
    b.legend(loc="lower right", ncol=2, frameon=False)
    for ax in (a, b):
        ax.set_ylim(6.55, -0.75)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    fig.text(
        0.05,
        0.083,
        "横线为地图配对 95% 区间。原动障交叉和迁移各 3,072 回合，其余各 1,536 回合。",
        color=MUTE,
    )
    fig.text(
        0.05,
        0.038,
        "新图独立复用第 16.5 轮冻结阈值。避免碰撞包括无碰撞超时，安全到达率另行统计。",
        color=MUTE,
    )
    fig.savefig(
        ROOT / "转向与纯减速.png", dpi=160, bbox_inches="tight", pad_inches=0.22
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
