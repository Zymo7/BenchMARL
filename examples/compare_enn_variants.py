"""Plot side-by-side training curves for the ENN / ENN(alpha=0) / GRU runs.

Usage:
    python examples/compare_enn_variants.py \
        --run enn:<path> --run enn_a0:<path> --run gru:<path> [-o out.png]

Each run path is the experiment folder (the one holding ``scalars/``).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_FIGURE_PATH = (
    Path(__file__).resolve().parent
    / "outputs/ENN_single_agent_navigation/figures/enn_comparison.png"
)

PANELS = [
    ("eval_reward_episode_reward_mean", "eval return"),
    ("eval_reward_episode_len_mean", "eval episode length (steps)"),
    ("collection_agents_info_agent_collision_rew", "collision reward / step"),
    ("collection_agents_info_obstacle_proximity_rew", "obstacle proximity reward / step"),
    ("collection_agents_info_pos_rew", "distance reward / step"),
    ("train_agents_explained_variance", "critic explained variance"),
    ("train_agents_entropy", "policy entropy"),
    ("train_agents_kl_approx", "approx KL"),
    ("collection_reward_episode_reward_mean", "collection return"),
    ("eval_agents_reward_episode_reward_mean", "eval return (agent group)"),
]


def load(run_dir, name):
    """Return (steps, values) for one scalar file."""
    run_dir = Path(run_dir)
    inner = run_dir
    for cand in run_dir.iterdir():
        if cand.is_dir() and (cand / "scalars").is_dir():
            inner = cand
            break
    f = inner / "scalars" / f"{name}.csv"
    if not f.exists():
        return None, None
    a = np.loadtxt(f, delimiter=",", ndmin=2)
    return a[:, 0], a[:, 1]


def smooth(y, k=9):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True,
                   help="label:path")
    p.add_argument("-o", "--output", type=Path, default=DEFAULT_FIGURE_PATH)
    args = p.parse_args()

    runs = []
    for r in args.run:
        label, path = r.split(":", 1)
        runs.append((label, path))

    fig, axes = plt.subplots(2, 5, figsize=(23, 8))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    colors = {label: palette[i % len(palette)] for i, (label, _) in enumerate(runs)}
    for ax, (name, title) in zip(axes.ravel(), PANELS):
        for label, path in runs:
            steps, vals = load(path, name)
            if vals is None:
                continue
            c = colors.get(label)
            ax.plot(steps, vals, alpha=0.25, color=c, lw=1)
            s = smooth(vals)
            ax.plot(steps[len(steps) - len(s):], s, color=c, lw=1.8, label=label)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xlabel("iteration")
    axes.ravel()[0].legend(fontsize=9)
    fig.suptitle(
        "IPPO on navigation_obs_avoidance: " + " vs ".join(label for label, _ in runs),
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=110)
    print(f"saved {args.output}")

    # Also emit the numbers behind the curves.
    print("\nfinal-20-iteration means:")
    for label, path in runs:
        row = []
        for name, _ in PANELS:
            _, vals = load(path, name)
            row.append(f"{name.split('_')[1][:9]}="
                       f"{vals[-20:].mean():.4g}" if vals is not None else "n/a")
        print(f"  {label:8s} " + "  ".join(row))


if __name__ == "__main__":
    main()
