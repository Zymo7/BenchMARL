"""Plot the two independent contributions using archived CSVs only."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

root = (
    Path(__file__).resolve().parents[2]
    / "outputs/HAN研究/18_环境记忆更新规则/G1独立确认"
)
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def rows(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


p = {r["arm"]: r for r in rows("paired.csv") if r["ref"] == "E0"}
q = {
    r["arm"]: float(r["delta"])
    for r in rows("lead.csv")
    if r["scene"] == "6" and r["mode"] == "matched"
}
for a in ["flat", "axis", "reverseWrite"]:
    q[a] = np.mean([float(r["delta"]) for r in rows("keys.csv") if r["arm"] == a])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 5.2), layout="constrained")
navy, green, orange = "#225678", "#008373", "#B74A22"
for a, label, color in [
    ("dynamic", "新读出与赫布记忆", navy),
    ("static", "同容量重训，间隙端无记忆", green),
    ("B", "原有界更新 B", orange),
]:
    y = [float(p[a][k]) for k in ["pre", "onset", "after", "next10", "late"]]
    ax.plot(
        range(5),
        y,
        label=label,
        color=color,
        marker="o",
        lw=2,
        ls="--" if a == "static" else "-",
    )
ax.axhline(0, color="#97a7b2", lw=0.8)
ax.set_xticks(range(5), ["22–31", "32", "33–36", "37–46", "47–61"])
ax.set_xlabel("时间步（第 32 步反向）", fontproperties=font)
ax.set_title(
    "三步间隙误差相对 E0 的降幅（%）", fontproperties=font, fontsize=14, pad=14
)
ax.set_ylim(-20, 70)
ax.legend(prop=font, frameon=False, loc="center right")
labels = {
    "flat": "固定均匀键",
    "axis": "固定单轴键",
    "dynamic": "学习键，风险倍率 1.5",
    "B": "学习键，风险倍率 1",
    "recent": "仅最近写入",
    "shuffle": "错配扇区",
    "reverseWrite": "全程反号写入",
    "mlp": "局部感知机",
    "negative": "反号读出",
}
for i, a in enumerate(labels):
    v = q[a]
    bx.barh(
        i,
        v,
        height=0.62,
        color=green if a in ("flat", "axis") else navy if v > 0 else orange,
    )
    bx.text(
        v + (0.5 if v > 0 else -0.5),
        i,
        f"{v:+.2f}",
        va="center",
        ha="left" if v > 0 else "right",
        fontsize=10,
    )
bx.set_yticks(range(len(labels)), labels.values(), fontproperties=font)
bx.invert_yaxis()
bx.axvline(0, color="#97a7b2", lw=0.8)
bx.set_xlim(-22, 29)
bx.set_title(
    "等误报下相对 E0 的提前量（毫秒）", fontproperties=font, fontsize=14, pad=14
)
bx.set_xlabel("场景 6 · 1,181 次首撞事件 · 每组 457 次误报", fontproperties=font)
for a in [ax, bx]:
    a.spines[["top", "right", "left"]].set_visible(False)
    a.tick_params(length=0, pad=6)
    a.grid(axis="y" if a == ax else "x", alpha=0.2)
    a.set_axisbelow(True)
fig.savefig(root / "独立确认.png", dpi=165)
