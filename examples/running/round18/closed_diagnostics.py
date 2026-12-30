"""Additional descriptive breakdowns and tracker checks on the saved episodes."""

from pathlib import Path
import csv
from itertools import combinations
import numpy as np

OUT = (
    Path(__file__).resolve().parents[2]
    / "outputs/HAN研究/18_环境记忆更新规则/三结构闭环"
)
NAMES = ["C0", "E0", "Scalar", "Hebb"]
TYPES = ["safe", "peer", "fixed", "moving", "multiple", "timeout"]


def read(mode, sc):
    with np.load(OUT / f"episodes-{mode}-{sc}.npz") as f:
        return dict(f)


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def evaluate():
    transitions = []
    actions = []
    subgroups = []
    diffs = []
    w = (
        np.random.default_rng(18408)
        .multinomial(256, [1 / 256] * 256, size=(10000, 5))
        .reshape(10000, -1)
        .astype(float)
        / 1280
    )
    for mode in ["frozen", "matched", "coverage"]:
        for sc in [6] if mode == "coverage" else [6, 7, 4, 5]:
            if not (OUT / f"episodes-{mode}-{sc}.npz").exists():
                continue
            d = read(mode, sc)
            y = d["y"]
            cat = np.select(
                [
                    d["safe"],
                    d["timeout"],
                    d["multi"],
                    d["peer"],
                    d["fixed"],
                    d["moving"],
                ],
                [0, 5, 4, 1, 2, 3],
                -1,
            )
            assert (cat >= 0).all()
            ref = d["first"][..., 0]
            before = (ref > 0) & (ref <= 32)
            untouched = ~before & (~d["change_pre"].any(-1))
            for j, a in enumerate(NAMES):
                act = d["first_action"][..., j]
                pre = (act > 0) & ((ref < 0) | (act <= ref))
                own = (act > 0) & (
                    (d["first"][..., j] < 0) | (act <= d["first"][..., j])
                )
                np.testing.assert_array_equal(pre, own)
                actions.append(
                    dict(
                        mode=mode,
                        scene=sc,
                        arm=a,
                        precontact=100 * pre.mean(),
                        all_actions=100 * (act > 0).mean(),
                        before_reverse=100 * d["change_pre"][..., j].mean(),
                        any_starts=d["starts"][..., j].mean(),
                    )
                )
            for i, j in combinations(range(4), 2):
                meta = dict(mode=mode, scene=sc, ref=NAMES[i], arm=NAMES[j])
                m = np.bincount(
                    (cat[..., i] * 6 + cat[..., j]).ravel(), minlength=36
                ).reshape(6, 6)
                for k, row in enumerate(m):
                    transitions.append(
                        dict(**meta, source=TYPES[k], **dict(zip(TYPES, row)))
                    )
                for label, mask in [
                    ("no_prior_brakes_or_hits", untouched),
                    ("baseline_contact_before", before),
                    ("baseline_contact_window", (ref > 32) & (ref <= 47)),
                    ("baseline_contact_late", ref > 47),
                    ("baseline_moving", d["moving"][..., 0]),
                    ("baseline_safe", d["safe"][..., 0]),
                ]:
                    old = y[..., i][mask]
                    new = y[..., j][mask]
                    subgroups.append(
                        dict(
                            **meta,
                            group=label,
                            n=len(old),
                            safe_ref=int((old == 0).sum()),
                            safe_new=int((new == 0).sum()),
                            hit_ref=int((old == 1).sum()),
                            hit_new=int((new == 1).sum()),
                        )
                    )
            if (
                sc in (6, 7)
                and mode == "frozen"
                and (OUT / f"episodes-frozen-{sc - 2}.npz").exists()
            ):
                z = read("frozen", sc - 2)
                for k in ("first_action", "first_alarm", "first"):

                    def prior(r):
                        a = r[k]
                        return np.where((a > 0) & (a <= 32), a, -1)

                    np.testing.assert_array_equal(prior(z), prior(d))
                for i, j in combinations(range(4), 2):
                    for key in ("collision", "safe", "moving"):

                        def change(r):
                            return r[key][..., j].astype(float) - r[key][..., i]

                        m = 100 * (change(d) - change(z)).mean(1).ravel()
                        lo, hi = np.percentile(w @ m, [2.5, 97.5])
                        diffs.append(
                            dict(
                                scene=sc,
                                ref=NAMES[i],
                                arm=NAMES[j],
                                metric=key,
                                diff=m.mean(),
                                lo=lo,
                                hi=hi,
                            )
                        )
    for name, r in [
        ("transitions", transitions),
        ("exposure", actions),
        ("subgroups", subgroups),
        ("reverse_effects", diffs),
    ]:
        if r:
            write(name, r)
    print(
        "Validated", len(actions), "arm summaries and", len(diffs), "event interactions"
    )


if __name__ == "__main__":
    evaluate()
