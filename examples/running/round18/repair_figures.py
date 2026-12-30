"""Plot only observed calibration quantities."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = (
    Path(__file__).resolve().parents[2] / "outputs/HAN研究/18_环境记忆更新规则/G1修正"
)


def read(stage):
    with (root / f"{stage}_summary.csv").open(encoding="utf-8-sig") as f:
        return {
            (r["arm"], r["mode"]): r for r in csv.DictReader(f) if r["scene"] == "6"
        }


new = read("new")
old = read("old")


def plot(name, labels, series, ylabel):
    fig, ax = plt.subplots(figsize=(6, 3.3), layout="constrained")
    for i, (key, vals) in enumerate(series.items()):
        ax.plot(
            labels,
            vals,
            marker="o",
            label=key,
            color=["#1b5971", "#c05532", "#43875c", "#8869b2", "#343434"][i],
        )
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(root / (name + ".png"), dpi=150)
    plt.close(fig)


plot(
    "windows",
    ["32", "33–36", "37–46", "47–61"],
    {
        a: [
            float(new[a, "frozen"][k])
            for k in ("tick32", "tick33_36", "tick37_46", "late")
        ]
        for a in ["E0", "B", "T", "D", "M"]
    },
    "3-step gap MAE",
)
plot(
    "risk",
    ["0.5×", "1×", "1.5×"],
    {
        label: [float(src[a, m]["delta"]) for a in arms]
        for src, arms, prefix in [
            (old, ["half", "E2", "high"], "Old E2"),
            (new, ["R0.5", "R1.0", "R1.5"], "New B"),
        ]
        for m in ("frozen", "matched")
        for label in [prefix + " / " + m]
    },
    "Lead vs E0 (ms)",
)
norms = [
    json.loads(p.read_text())["norms"]
    for p in sorted((root / "results").glob("18040?-?-6.json"))
]
assert len(norms) == 6
arms = ["B", "T", "D", "S", "M"]
x = np.arange(len(arms))
fig, ax = plt.subplots(figsize=(6, 3.3), layout="constrained")
for i, label in enumerate(["Proposed", "Applied"]):
    ax.bar(
        x + (i - 0.5) * 0.36,
        [np.mean([n[a][i] for n in norms]) for a in arms],
        width=0.36,
        color=["#1b5971", "#c05532"][i],
        label=label,
    )
ax.set_xticks(x, arms)
ax.set_ylabel("Mean update norm")
ax.legend(frameon=False)
fig.savefig(root / "updates.png", dpi=150)
plt.close(fig)
with (root / "new_ci.csv").open(encoding="utf-8-sig") as f:
    ci = {(r["arm"], r["metric"]): r for r in csv.DictReader(f)}
arms += ["R1.5"]
fig, ax = plt.subplots(figsize=(6, 3.3), layout="constrained")
for i, a in enumerate(arms):
    row = ci[a, "gain"]
    ax.plot([float(row["lo"]), float(row["hi"])], [i, i], color="#1b5971")
    ax.scatter(float(new[a, "frozen"]["gain"]), i, color="#1b5971")
ax.axvline(3, ls="--", color="#c05532", label="G1 minimum")
ax.set_yticks(range(len(arms)), arms)
ax.set_xlabel("Gap MAE reduction vs E0 (%) with 95% interval")
ax.legend(frameon=False)
fig.savefig(root / "gain.png", dpi=150)
