"""Research figures for the corrected round 14 comparison, based on verified data."""

import numpy as np
from .figures import GREEN, BLUE, ORANGE, GRID, MUTE, INK, header, plt
from .review import read, REVIEW, SETS, series

FIG = REVIEW / "figures"
SPLIT_NAMES = ("主测试", "同分布复核", "新布局复核")
BRANCH_ORDER = [
    "HA0",
    "HA1",
    "HB0",
    "HB1",
    "HC0",
    "HC1",
    "Lag3",
    "Joint",
    "FF0",
    "FF1",
    "GRU0",
    "GRU1",
]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG / f"{name}.png",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor="white",
    )
    plt.close(fig)


def before_after(data):
    groups = ["R00", "prefix", "HC1", "Joint", "FF1", "GRU1", "Lag3", "HB0"]
    labels = [
        "R00  ·  完整 P3",
        "冻结 P3  ·  HC1 关读",
        "HC1  ·  开读",
        "Joint",
        "FF1",
        "GRU1",
        "Lag3",
        "HB0",
    ]
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True)
    fig.subplots_adjust(top=0.78, left=0.19, right=0.96, wspace=0.12, bottom=0.17)
    header(
        fig,
        "运动场景  /  逐子步检查后，碰撞率上升",
        "主测试每行 768 回合。灰色空心圆为原步末口径，实心圆为修正口径。两次计分使用相同的仿真轨迹。",
    )
    axs[0].set_yticks(range(len(groups)), labels)
    for a, k, title, c, limits in [
        (axs[0], "safe", "团队安全到达率  (%)", GREEN, (75, 94)),
        (axs[1], "hit", "团队碰撞率  (%)", ORANGE, (5, 25)),
    ]:
        a.set_title(title, loc="left")
        a.set_xlim(*limits)
        a.set_ylim(len(groups) - 0.5, -0.5)
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
        a.axhspan(1.56, 2.44, color="#F0F6FA", zorder=-1)
        for i, g in enumerate(groups):
            row = data[g, "test", "moving", "on"]
            old, new = map(float, [row["old_" + k], row[k]])
            sign = 1 if new > old else -1
            a.plot([old, new], [i, i], color="#B1C2CF", lw=2.5)
            a.scatter(old, i, color="white", edgecolor=MUTE, s=65, zorder=4)
            a.scatter(new, i, color=c, s=65, zorder=4)
            a.text(
                new + sign * 0.51,
                i,
                f"{new:.2f}",
                weight="bold",
                color=c,
                va="center",
                ha="left" if sign > 0 else "right",
                size=10.5,
            )
            a.text(
                old - sign * 0.5,
                i,
                f"{old:.2f}",
                color=MUTE,
                va="center",
                ha="right" if sign > 0 else "left",
                size=10.5,
            )
    fig.text(
        0.055,
        0.046,
        "碰撞判据始终为表面间隙 ≤ 0.005。新增检查点包括动障更新后与 5 个积分子步。无碰撞超时单列，因此左右之和可能小于 100%。",
        size=10.8,
        color=MUTE,
    )
    save(fig, "运动场景修正前后")


def effects(rows):
    data = {(r["candidate"], r["split"]): r for r in rows if r["layout"] == "moving"}
    fig, axs = plt.subplots(1, 3, figsize=(15.8, 8.75), sharey=True)
    fig.subplots_adjust(top=0.795, bottom=0.16, left=0.11, right=0.97, wspace=0.09)
    header(
        fig,
        "开启修正支路后，运动场景安全到达率如何变化？",
        "圆点为开读减关读的百分点差，水平线为固定训练种子的 95% 地图重采样区间。绿色表示点估计为正，灰色竖线为零。",
    )
    axs[0].set_yticks(range(len(BRANCH_ORDER)), BRANCH_ORDER)
    bounds = [
        float(row[f"safe_{part}"]) for row in data.values() for part in ("lo", "hi")
    ]
    xlo = min(-3.5, np.floor(min(bounds)) - 0.25)
    xhi = max(3.5, np.ceil(max(bounds)) + 0.25)
    for a, sp, caption in zip(axs, SETS, SPLIT_NAMES):
        a.set_title(caption, loc="left", fontsize=14)
        a.set_xlim(xlo, xhi + 1.3)
        a.set_xticks(list(range(-int(-xlo // 2) * 2, int(xhi) + 1, 2)))
        a.set_ylim(11.65, -0.7)
        a.set_axisbelow(True)
        a.axvspan(2, xhi, color="#EFF8F6")
        a.axvline(0, lw=1.4, color="#94A8B8")
        a.axvline(2, lw=1.1, color=GREEN, ls="--")
        a.axhspan(4.55, 5.45, color="#EBF1F7")
        a.axhline(7.5, lw=1.2, color=GRID)
        a.set_xlabel("安全到达率差（百分点）")
        for i, g in enumerate(BRANCH_ORDER):
            row = data[g, sp]
            v, lo, hi = [float(row[k]) for k in ("safe_pp", "safe_lo", "safe_hi")]
            color = GREEN if v > 0 else ORANGE if v < 0 else MUTE
            a.plot([lo, hi], [i, i], c=color, lw=2, solid_capstyle="round")
            a.scatter(v, i, c=color, s=59, edgecolors="white", zorder=3)
            a.text(
                xhi + 1.19,
                i,
                f"{v:+.2f}" if v else "0.00",
                ha="right",
                va="center",
                weight="bold" if g == "HC1" else "normal",
                color=color,
                fontsize=10.4,
            )
    fig.text(
        0.055,
        0.056,
        "绿色虚线标出原定的 +2 个百分点门槛，还需满足碰撞不增加。下方四行为前馈和 GRU 对照。冻结组关读等于第 512 批 P3，Joint 使用自身静态头。",
        color=MUTE,
        fontsize=10.7,
    )
    save(fig, "开关支路配对效应")


def missed():
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.25), sharey=True)
    fig.subplots_adjust(top=0.78, left=0.097, right=0.968, bottom=0.20, wspace=0.11)
    header(
        fig,
        "哪些碰撞被步末检查漏掉了？",
        "运动主测试，每点对应一个训练种子与地图的组合。横轴为原有最小间隙，纵轴为加入子步后的最小间隙，虚线为同一碰撞阈值。",
    )
    for ax, g in zip(axs, ("R00", "HC1")):
        d = series(g, "test", "on")
        old, new = [d[key][:, 256:].ravel() for key in ("endpoint_gap", "gap")]
        extra = (old > 0.005) & (new <= 0.005)
        force = d["peak_force"][:, 256:].ravel() > 0
        ax.set_title(
            f"{g}    /    新增 {extra.sum()} 个碰撞回合，其中 {(extra & force).sum()} 个有接触力",
            loc="left",
            size=12.4,
        )
        ax.set_xlim(-0.053, 0.18)
        ax.set_ylim(-0.055, 0.12)
        ax.axvline(0.005, ls="--", color=MUTE, lw=1)
        ax.axhline(0.005, ls="--", color=MUTE, lw=1)
        ax.fill_between([0.005, 0.18], -0.055, 0.005, color="#FFF1E7")
        ax.plot([-0.05, 0.12], [-0.05, 0.12], lw=1, c=GRID)
        ax.set_xlabel("只查步末的最小间隙")
        for flag, c, title, alpha in [
            (old <= 0.005, BLUE, "原先已检出", 0.43),
            (new > 0.005, "#86A299", "始终无碰撞", 0.36),
            (extra, ORANGE, "新增碰撞", 0.85),
        ]:
            ax.scatter(
                old[flag],
                new[flag],
                s=16,
                c=c,
                edgecolors="none",
                alpha=alpha,
                label=title,
            )
        if g == "HC1":
            x, y = old[256 + 52], new[256 + 52]
            ax.scatter(x, y, facecolors="none", edgecolors=INK, s=92, lw=1.3)
            ax.annotate(
                "运动图 52",
                xy=(x, y),
                xytext=(0.062, -0.039),
                arrowprops=dict(arrowstyle="->", color=INK),
                size=10.5,
            )
        ax.legend(loc="upper left", frameon=False, fontsize=10)
    axs[0].set_ylabel("加入物理子步后的最小间隙")
    fig.text(
        0.055,
        0.048,
        "浅橙色区域为漏检。负间隙表示圆盘重叠。坐标只放大阈值附近，图题计数包含全部 768 个回合。",
        size=11,
        color=MUTE,
    )
    save(fig, "步末漏检分布")


def build():
    counts = {
        (r["group"], r["split"], r["layout"], r["mode"]): r for r in read("outcomes")
    }
    before_after(counts)
    effects(read("read_effects"))
    missed()


if __name__ == "__main__":
    build()
