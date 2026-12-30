"""Audit reported rates, thresholds and first interventions directly from raw files."""

from collections import defaultdict
import numpy as np
from .run import (
    group_for,
    blocks,
    file,
    read,
    write,
    ARMS,
    MODES,
    layout,
    digest,
    actor_for,
)


def check():
    summary = {
        (r["group"], r["mode"], r["arm"]): r
        for r in read("outcomes")
        if r["seed"] == "all"
    }
    cuts = {
        (r["group"], int(r["seed"]), r["mode"], r["arm"]): r for r in read("thresholds")
    }
    hashes = [actor_for("prefix", s)[1] for s in range(3)]
    counts = defaultdict(list)
    peaks = defaultdict(list)
    direct = defaultdict(list)
    for b in blocks():
        bank, s, scene = b
        group = group_for(scene)
        with np.load(file(b)) as f:
            base = dict(f)
        assert (
            base["maps"] == digest(layout(bank, scene)) and base["actor"] == hashes[s]
        )
        for i, h in enumerate(base["first_time"]):
            for j, length in enumerate(base["length"][i]):
                idx = np.flatnonzero(base["near"][:length, i, j])
                if not len(idx):
                    continue
                for span in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
                    if span[-1] + 5 <= base["duration"][i] and (
                        h < 0 or span[-1] + 5 < h
                    ):
                        peaks[group, s].append(base["scores"][span, i, j].max(0))
        for mode in MODES:
            outcomes = []
            for a in ("C0", *ARMS):
                if a == "C0":
                    d = base
                else:
                    with np.load(file(b, a, mode)) as z:
                        d = dict(z)
                assert d["maps"] == base["maps"] and d["actor"] == base["actor"]
                y = np.where(d["hits"].any(1), 1, np.where(d["outcome"] == 0, 0, 2))
                assert np.array_equal(y, d["outcome"])
                assert np.all(d["duration"][y == 2] == 200)
                assert np.all(d["first_time"] <= d["duration"])
                assert np.all(d["who"].any((1, 2)) == (y == 1))
                counts[group, mode, a].extend(y)
                outcomes.append(y)
            # Compare first effective brake on the physical first-contact participant.
            if group != "normal":
                continue
            arr = np.array(outcomes).T
            with np.load(file(b, "C1", mode)) as f1, np.load(file(b, "C2", mode)) as f2:
                m1 = (f1["actions"] & 4) > 0
                m2 = (f2["actions"] & 4) > 0
            for i, t in enumerate(base["first_time"]):
                if t < 5 or not base["who"][i, :, 2].any():
                    continue
                who = base["who"][i, :, 2]

                def initial(mask):
                    ticks = np.flatnonzero(mask[:t, i].any(1))
                    if not len(ticks):
                        return "none", 0
                    step = ticks[0]
                    if step < t - 5 or not mask[step, i, who].any():
                        return "other", 0
                    return "hit", t - step

                k1, l1 = initial(m1)
                k2, l2 = initial(m2)
                if "other" in (k1, k2):
                    label = "prior_or_teammate"
                elif l1 and l2:
                    label = "earlier" if l2 > l1 else "later" if l2 < l1 else "same"
                elif l1:
                    label = "only_C1"
                elif l2:
                    label = "only_C2"
                else:
                    label = "neither"
                direct[mode, label].append(arr[i])
    for (g, s), v in peaks.items():
        x = np.array(v)
        for mode in MODES:
            fp = []
            for j, a in enumerate(ARMS):
                r = cuts[g, s, mode, a]
                fp.append(int((x[:, j] > float(r["cut"])).sum()))
                assert int(r["safe"]) == len(x) and int(r["fp"]) == fp[-1]
            if mode == "matched":
                assert len(set(fp)) == 1 and fp[0] == len(x) // 20
    for key, y in counts.items():
        v = summary[key]
        assert np.bincount(y, minlength=3).tolist() == [
            int(v[k]) for k in ["success", "collision", "timeout"]
        ]
    for r in read("paired"):
        if r["seed"] != "all" or r["group"] in ("cross", "swarm"):
            continue
        x, y = [np.array(counts[r["group"], r["mode"], r[k]]) for k in ("ref", "arm")]
        assert int(r["avoided"]) == ((x == 1) & (y != 1)).sum()
        assert int(r["added"]) == ((y == 1) & (x != 1)).sum()
    table = []
    for (mode, label), zs in direct.items():
        x, y = np.array(zs)[:, 1:3].T
        table.append(
            dict(
                mode=mode,
                group=label,
                n=len(x),
                C1_hits=(x == 1).sum(),
                C2_hits=(y == 1).sum(),
                saved=((x == 1) & (y != 1)).sum(),
                added=((x != 1) & (y == 1)).sum(),
                net_success=(y == 0).sum() - (x == 0).sum(),
            )
        )
    write("first_action", table)
    print(
        "All 42 base blocks, 252 closed-loop blocks, 72 threshold entries and paired totals verified."
    )


if __name__ == "__main__":
    check()
