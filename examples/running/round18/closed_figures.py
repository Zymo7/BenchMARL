"""Descriptive plots from frozen CSVs. All differences are percentage points."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = (
    Path(__file__).resolve().parents[2]
    / "outputs/HAN研究/18_环境记忆更新规则/三结构闭环"
)
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
blue, green, red, grey = "#245983", "#08776a", "#c4522a", "#58656f"


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def chart():
    rows = read("paired") + read("coverage_paired")
    ds = {(r["mode"], int(r["scene"]), r["ref"]): r for r in rows if r["arm"] == "Hebb"}
    labels = [
        "交叉反向 · 主分析",
        "群体反向",
        "交叉无反向",
        "群体无反向",
        "交叉反向 · 分场景校准",
        "交叉反向 · 匹配干预覆盖",
    ]
    specs = [("frozen", sc) for sc in [6, 7, 4, 5]] + [("matched", 6), ("coverage", 6)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained", sharey=True)
    for ax, k, title in zip(
        axes,
        ["collision", "safe"],
        ["碰撞率差（百分点） · 左侧更好", "安全到达率差（百分点） · 右侧更好"],
    ):
        ax.axvline(0, color=grey, lw=1)
        for i, (m, sc) in enumerate(specs):
            for j, (ref, label, color) in enumerate(
                [("E0", "赫布减无额外记忆", blue), ("Scalar", "赫布减标量记忆", green)]
            ):
                r = ds[m, sc, ref]
                v, lo, hi = [float(r[k + key]) for key in ("", "_lo", "_hi")]
                ax.errorbar(
                    v,
                    i - 0.13 + j * 0.26,
                    xerr=[[v - lo], [hi - v]],
                    fmt="o",
                    markersize=5,
                    lw=1.6,
                    capsize=3,
                    color=color,
                    label=label if not i else None,
                )
        ax.set_title(title, fontproperties=font, fontsize=13, pad=12)
        ax.grid(axis="x", alpha=0.18)
        ax.axhline(3.5, color="#c9cfd4", ls="--", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_yticks(range(len(labels)), labels, fontproperties=font)
        ax.set_ylim(5.6, -0.65)
        ax.set_xlabel("点为配对差，横线为 95% 区间", fontproperties=font)
    mx = max(abs(v) for ax in axes for v in ax.get_xlim())
    for ax in axes:
        ax.set_xlim(-mx, mx)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=2,
        prop=font,
        frameon=False,
    )
    fig.savefig(OUT / "结构对照.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def tradeoff():
    rows = read("paired")
    fig, ax = plt.subplots(figsize=(8.5, 3.7), layout="constrained")
    refs = [("C0", "E0"), ("E0", "Scalar"), ("E0", "Hebb"), ("Scalar", "Hebb")]
    for i, (a, b) in enumerate(refs):
        v = next(
            r
            for r in rows
            if r["arm"] == b
            and r["ref"] == a
            and r["scene"] == "6"
            and r["mode"] == "frozen"
        )
        pos, neg = int(v["avoided"]), int(v["created"])
        for n, color, lab in [(pos, green, "避免碰撞"), (-neg, red, "新增碰撞")]:
            ax.barh(i, n, 0.52, color=color, label=lab if not i else None)
            ax.text(
                n + (6 if n > 0 else -6),
                i,
                str(abs(n)),
                ha="left" if n > 0 else "right",
                va="center",
                color=color,
            )
        ax.text(550, i, f"净减少 {pos - neg}", fontproperties=font, va="center")
    ax.set_yticks(
        range(len(refs)),
        ["P3 → 无额外记忆", "无额外记忆 → 标量", "无额外记忆 → 赫布", "标量 → 赫布"],
        fontproperties=font,
    )
    ax.axvline(0, color=grey, lw=0.9)
    ax.set_xlim(-160, 685)
    ax.set_ylim(3.5, -0.5)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.18),
        ncol=2,
        prop=font,
        frameon=False,
    )
    ax.set_xlabel(
        "交叉反向主场景，3,840 组配对。避免碰撞包括转为超时的样本。",
        fontproperties=font,
    )
    fig.savefig(OUT / "碰撞变化.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart()
    tradeoff()
