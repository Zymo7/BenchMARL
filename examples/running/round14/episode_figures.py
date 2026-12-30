"""Per-agent curves and paired time-domain diagnostics for the HC1 episode."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.ticker import FuncFormatter

OUT = (
    Path(__file__).resolve().parents[2]
    / "outputs/HAN研究/14_避障与避碰/回放_HC1_运动图52"
)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fontManager.addfont(FONT)
NAVY = "#162E43"
MUTE = "#4F667D"
BAND = "#FEF2D7"
GRID = "#E0E8EE"
COLORS = ["#2467B5", "#008375", "#CB5B18", "#805BB3"]
ALERT = "#BE3453"
plt.rcParams.update(
    {
        "font.family": FontProperties(fname=FONT).get_name(),
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.unicode_minus": False,
        "axes.labelcolor": MUTE,
        "text.color": NAVY,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlepad": 13,
        "axes.titleweight": "bold",
    }
)


def head(fig, title, sub):
    fig.text(0.044, 0.942, title, weight="bold", fontsize=21)
    fig.text(0.045, 0.897, sub, color=MUTE, fontsize=12)


def write(fig, title):
    fig.savefig(OUT / (title + ".png"), dpi=145, facecolor="white")
    plt.close(fig)


def overview(d):
    fig, axs = plt.subplots(4, 3, figsize=(16, 9.7))
    fig.subplots_adjust(
        left=0.118, right=0.968, top=0.792, bottom=0.126, hspace=0.46, wspace=0.22
    )
    head(
        fig,
        "四个智能体的快权重与动作修正",
        "HC1   /   训练种子 1   /   运动图 52      ·      同列共用量程，圆点标出各自峰值。浅黄色区间为第 36–46 步，红虚线为第 46 步。",
    )
    steps = np.arange(1, 149)
    for i, c in enumerate(COLORS):
        end = d["arrived"][:, i].argmax() + 1
        y = axs[i, 0].get_position().y0 + 0.058
        fig.text(0.037, y, f"A{i + 1}", size=19, color=c, weight="bold")
        fig.text(0.037, y - 0.029, f"{end} 步到达", size=10, color=MUTE)
        for j, (k, title, lim) in enumerate(
            [
                ("norm", r"快权重大小  $\Vert E_t\Vert_F$", 2.4),
                ("change", r"单步净变化  $\Vert E_t-E_{t-1}\Vert_F$", 1.8),
                ("du", r"同状态动作修正  $\Vert\Delta u_t\Vert_2$", 0.020),
            ]
        ):
            ax = axs[i, j]
            if i == 0:
                ax.set_title(title, loc="left", fontsize=14)
            if end < 148:
                ax.axvspan(end, 148, color="#F0F3F6", lw=0)
            ax.axvspan(36, 46, color=BAND, lw=0)
            ax.axvline(46, lw=1.1, color=ALERT, ls="--")
            a = d[k][:end, i]
            t = a.argmax() + 1
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID)
            ax.plot(steps[:end], a, lw=1.55, color=c)
            ax.fill_between(steps[:end], 0, a, color=c, alpha=0.08)
            ax.scatter(t, a.max(), s=42, c=c, edgecolors="white", zorder=3)
            ax.text(
                t + 3,
                a.max() - 0.005 * lim,
                f"{t} 步",
                size=10,
                color=c,
                va="top" if a.max() > lim * 0.85 else "center",
                bbox=dict(boxstyle="round,pad=.14", fc="white", ec="none", alpha=0.9),
            )
            ax.set_xlim(0, 148)
            ax.set_ylim(-lim * 0.025, lim)
            ax.set_xticks([0, 20, 46, 70, 100, 125, 148])
            ax.set_yticks([0, lim / 2, lim])
            if j == 2:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:.2f}"))
            ax.tick_params(labelsize=9.5)
    fig.text(
        0.044,
        0.046,
        "横轴为仿真步，每步 0.1 秒。每个智能体独立维护 16 × 8 矩阵，先读后写。灰区为到达后停驻，曲线截止于到达步，省略随后清零。",
        color=MUTE,
        fontsize=11.6,
    )
    write(fig, "四智能体快权重与动作")


def signed(d):
    fig, axs = plt.subplots(
        4, 2, figsize=(15.5, 10.5), gridspec_kw=dict(width_ratios=(1.15, 1))
    )
    fig.subplots_adjust(
        left=0.102, right=0.968, top=0.797, bottom=0.145, hspace=0.40, wspace=0.14
    )
    head(
        fig,
        "快权重的正负变化与扇区分布",
        "左列展示每个智能体活跃期内极差最大的三个不同扇区各自的代表元素。右列展示全部 128 个元素，按 8 个雷达扇区排列，每个扇区有 16 行。",
    )
    for i, c in enumerate(COLORS):
        end = d["arrived"][:, i].argmax() + 1
        e = d["E"][:end, i].transpose(0, 2, 1).reshape(end, 128)
        t = np.arange(1, end + 1)
        left, r = axs[i]
        if i == 0:
            left.set_title("元素值   /   图例依次为特征行、扇区列", loc="left")
            r.set_title("全矩阵   /   从上至下为扇区 1–8", loc="left")
        fig.text(
            0.028,
            left.get_position().y0 + 0.05,
            f"A{i + 1}",
            size=18,
            color=c,
            weight="bold",
        )
        for ax in (left, r):
            ax.set_xlim(0, 148)
            ax.axvspan(end, 148, color="#EFF3F6", lw=0)
            ax.axvline(46, color=ALERT, lw=1.15, ls="--", zorder=3)
            ax.set_xticks([0, 20, 46, 70, 100, 125, 148])
            ax.tick_params(labelsize=9.5)
        left.set_ylim(-0.65, 0.8)
        left.set_yticks([-0.5, 0, 0.5])
        left.axhline(0, color="#C7D4DD", lw=1.15)
        ranges = np.ptp(e, axis=0).reshape(8, 16)
        sectors = ranges.max(1).argsort()[::-1][:3]
        chosen = sectors * 16 + ranges.argmax(1)[sectors]
        for k, col in zip(chosen, ["#1564A8", "#C05B23", "#7D4C9E"]):
            left.plot(
                t, e[:, k], lw=1.5, label=f"E[{k % 16 + 1}, {k // 16 + 1}]", color=col
            )
        left.legend(
            frameon=True,
            edgecolor="none",
            loc="upper right",
            ncol=3,
            fontsize=9.5,
            borderpad=0.15,
            columnspacing=1,
        )
        im = r.imshow(
            e.T,
            cmap="RdBu_r",
            vmin=-0.67,
            vmax=0.67,
            extent=(0.5, end + 0.5, 128, 0),
            aspect="auto",
            interpolation="nearest",
        )
        r.set_yticks([8, 56, 120], ["1", "4", "8"])
        for k in range(1, 8):
            r.axhline(k * 16, color="#A7B9C4", alpha=0.48, lw=0.45)
    colorbar = fig.colorbar(
        im,
        cax=fig.add_axes([0.603, 0.06, 0.313, 0.012]),
        orientation="horizontal",
        ticks=[-0.6, -0.3, 0, 0.3, 0.6],
    )
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=10)
    fig.text(
        0.042,
        0.054,
        "横轴为仿真步，红虚线标出第 46 步。灰区为停驻。行列编号从 1 起。",
        size=11,
        color=MUTE,
    )
    write(fig, "快权重元素与扇区")


def readrows(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def detail(d):
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 10))
    fig.subplots_adjust(
        left=0.088, right=0.964, top=0.795, bottom=0.134, hspace=0.62, wspace=0.24
    )
    head(
        fig,
        "A3 的轨迹分叉与碰撞复核",
        "全程开读和全程关读使用相同的策略参数、地图与初始状态。左图观察控制指令，右图核对第 46 步末和随后两个控制步内的真实间隙。",
    )
    (a, b), (c, e) = axs
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(labelsize=10.3)
    t = np.arange(15, 47)
    sl = slice(14, 46)
    a.set_title("01  /  当步直接修正与两条轨迹的动作差", loc="left", size=14)
    a.plot(
        t,
        np.linalg.norm(d["u"][sl, 2] - d["off_u"][sl, 2], axis=-1),
        lw=2.2,
        c=COLORS[0],
        label="两条轨迹的动作差",
    )
    a.plot(t, d["du"][sl, 2], lw=2.2, c=COLORS[2], label="同状态动作修正")
    a.axvline(36, color=MUTE, ls=":")
    a.set_yscale("log")
    a.set_ylim(1e-6, 1.5)
    a.set_yticks([1e-6, 1e-4, 0.01, 1], ["0.000001", "0.0001", "0.01", "1"])
    a.set_ylabel("动作差范数  /  对数轴")
    a.set_xlabel("仿真步")
    a.set_xlim(15, 46)
    a.set_xticks([15, 20, 25, 29, 32, 36, 41, 46])
    a.legend(loc="upper left", frameon=False, fontsize=10)
    a.annotate(
        "第 36 步分叉",
        xy=(36, 0.33),
        xytext=(30, 0.15),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=MUTE),
    )
    b.set_title("02  /  关闭谁的读出会改变第 46 步判定？", loc="left", size=14)
    paired = readrows("配对干预.csv")
    idx = [0, 8, 4, 2, 1, 15]
    gaps = [float(paired[j]["A3_gap46"]) for j in idx]
    b.bar(
        range(6),
        gaps,
        width=0.65,
        color=[COLORS[1] if x > 0.005 else ALERT for x in gaps],
    )
    b.axhline(0.005, color=NAVY, ls="--", lw=1.2)
    b.set_xticks(range(6), ["全开", "关 A1", "关 A2", "关 A3", "关 A4", "全关"])
    b.set_yticks(
        [0, 0.0025, 0.005, 0.0075, 0.01], ["0", "0.0025", "0.005", "0.0075", "0.010"]
    )
    b.set_ylim(0, 0.0115)
    for i, v in enumerate(gaps):
        b.text(
            i,
            v + 0.00016 if v > 0.005 else v - 0.0008,
            f"{v:.5f}",
            ha="center",
            color=NAVY if v > 0.005 else "white",
            fontsize=10,
        )
    b.set_ylabel("A3 与动障的步末间隙")
    b.set_xlabel("虚线为原评测阈值 0.005")
    c.set_title("03  /  第 36 步，单束回波放大了动作差", loc="left", size=14)
    row = readrows("单束雷达复核.csv")[1]
    assert row["step"] == "36" and row["off_agents"] == "1234"
    vals = [float(row[k + "_y"]) for k in ("on", "same_base", "swapped", "paired")]
    labels = ["全开", "只关当步读出", "只换第 19 束", "全程关读"]
    c.barh(
        range(4), vals, color=[COLORS[2], COLORS[2], COLORS[0], COLORS[0]], height=0.59
    )
    c.set_xlim(-0.66, 0)
    c.set_yticks(range(4), labels, fontsize=10)
    c.invert_yaxis()
    c.set_xlabel("A3 的纵向控制指令")
    c.grid(False)
    c.grid(axis="x", color=GRID)
    for i, v in enumerate(vals):
        c.text(
            v + 0.016, i, f"{v:.4f}", va="center", color="white", size=11, weight="bold"
        )
    e.set_title("04  /  步末间隙恢复，子步却有重叠", loc="left", size=14)
    records = readrows("A3物理子步.csv")
    e.axhspan(-0.04, 0, color="#FCE9ED")
    e.axhline(0.005, color=MUTE, lw=1, ls="--")
    e.axhline(0, color=ALERT, lw=0.8)
    for mode, color, legend in (("on", COLORS[1], "全开"), ("off", COLORS[0], "全关")):
        vals = [
            float(row["gap"])
            for row in records
            if row["mode"] == mode
            and (
                int(row["step"]) in (47, 48)
                or (row["step"] == "46" and row["substep"] == "5")
            )
        ]
        e.plot(np.arange(13), vals, color=color, lw=2, marker="o", ms=4.5, label=legend)
    e.set_xticks(
        [0, 1, 3, 6, 7, 9, 12],
        ["46 末", "47 初", "子步 2", "47 末", "48 初", "子步 2", "48 末"],
    )
    e.set_xlim(-0.3, 12.35)
    e.set_ylim(-0.04, 0.07)
    e.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    e.set_ylabel("A3 与动障的表面间隙")
    e.set_xlabel("按计算顺序排列，横轴间隔不代表等长时间")
    fig.text(
        0.044,
        0.037,
        "第 47、48 步初先更新动障，再进行 5 次积分。阴影表示两圆盘重叠。全开时第 47 步初间隙为 −0.03019，至步末已恢复为 +0.02451。",
        color=MUTE,
        fontsize=11.2,
    )
    write(fig, "A3轨迹分叉与碰撞复核")


if __name__ == "__main__":
    data = dict(np.load(OUT / "快权重与轨迹.npz"))
    overview(data)
    signed(data)
    detail(data)
