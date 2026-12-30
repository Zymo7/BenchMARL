"""Extract independent team-first contacts and contiguous safe approaches."""

from dataclasses import dataclass
import csv
from collections import Counter
import numpy as np
from .replay import ROOT, ARMS, CAL, path, layout, digest, actor_for, ONSET

BUDGETS = (1, 2, 5, 10, 20)
TABLE = ROOT / "tables"


def write(name, rows):
    rows = list(rows)
    TABLE.mkdir(parents=True, exist_ok=True)
    with (TABLE / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (TABLE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@dataclass
class Group:
    safe: np.ndarray
    safe_id: np.ndarray
    ticks: np.ndarray
    score: np.ndarray
    times: np.ndarray
    event_id: np.ndarray
    scene: np.ndarray
    kind: np.ndarray
    meta: np.ndarray

    def select(self, kinds, scenes=None):
        m = np.isin(self.kind, kinds)
        if scenes is not None:
            m &= np.isin(self.scene, scenes)
        return Group(
            self.safe,
            self.safe_id,
            self.ticks,
            self.score[m],
            self.times[m],
            self.event_id[m],
            self.scene[m],
            self.kind[m],
            self.meta[m],
        )


def spans(near, length, first, duration, start=0):
    # Last frame of each safe run must have a fully observed 5-step future.
    on = near[:length].copy()
    on[:start] = False
    edges = np.flatnonzero(np.diff(on, prepend=False, append=False))
    for lo, hi in edges.reshape(-1, 2):
        if hi + 4 <= duration and (first < 0 or hi + 4 < first):
            yield lo, hi


def leads(phase):
    # Stored step numbers are one-based. Phase 6 is the post-step reset.
    assert 0 <= phase <= 6
    return np.arange(4, -1, -1) * 100 + min(phase, 5) * 20


def load_job(job, hash_):
    with np.load(path(job)) as src:
        d = dict(src)
    bank, seed, scene = job
    assert tuple(d["job"]) == job and str(d["maps"]) == digest(layout(bank, scene))
    assert str(d["actor"]) == hash_
    if scene >= 6:
        with np.load(path((bank, seed, scene - 2))) as other:
            assert other["maps"] == d["maps"]
            z = other["scores"]
            ix = np.arange(ONSET + 1)[:, None, None] < np.minimum(
                d["length"], other["length"]
            )
            np.testing.assert_allclose(
                d["scores"][: ONSET + 1][ix], z[: ONSET + 1][ix], atol=1e-5, rtol=1e-5
            )
    return d


def assemble(seed, banks, scenes):
    sha = actor_for("prefix", seed)[1]
    safe = []
    sid = []
    scores = []
    times = []
    ids = []
    layouts = []
    kinds = []
    meta = []
    logs = []
    for bi, bank in enumerate(banks):
        for scene in scenes:
            d = load_job((bank, seed, scene), sha)
            start = ONSET + 1 if scene >= 6 else 0
            c = Counter(
                dict(
                    episodes=256,
                    no_hit=0,
                    peer=0,
                    fixed=0,
                    moving=0,
                    mixed=0,
                    pre_reverse=0,
                    straddle=0,
                    parked=0,
                    short=0,
                    used=0,
                    safe=0,
                )
            )
            for i, f in enumerate(d["first"]):
                mid = bi * 256 + i
                length = d["length"][i]
                for a in range(4):
                    for lo, hi in spans(
                        d["near"][:, i, a], length[a], f, d["duration"][i], start
                    ):
                        safe.append(d["scores"][lo:hi, i, a])
                        sid.append(mid)
                        c["safe"] += 1
                if f < 0:
                    c["no_hit"] += 1
                    continue
                who = d["who"][i]
                hit = who.any(0)
                c["mixed"] += int(hit.sum() > 1)
                if hit[2] and scene >= 4:
                    kind = "moving"
                    agents = who[:, 2]
                elif hit[1] or hit[2]:
                    kind = "fixed"
                    agents = who[:, 1:].any(1)
                else:
                    kind = "peer"
                    agents = who[:, 0]
                c[kind] += 1
                agents = agents & (length == f)
                if not agents.any():
                    c["parked"] += 1
                    continue
                if f < 5:
                    c["short"] += 1
                    continue
                if f - 5 < start:
                    c["pre_reverse" if f <= start else "straddle"] += 1
                    continue
                c["used"] += 1
                scores.append(d["scores"][f - 5 : f, i][:, agents].max(1))
                times.append(leads(d["phase"][i]))
                ids.append(mid)
                layouts.append(scene)
                kinds.append(kind)
                meta.append(
                    (
                        bank,
                        i,
                        f,
                        d["phase"][i],
                        sum(1 << j for j in np.flatnonzero(agents)),
                    )
                )
            assert (
                c["used"]
                + sum(
                    c[k]
                    for k in ("no_hit", "pre_reverse", "straddle", "parked", "short")
                )
                == 256
            )
            logs.append(dict(bank=bank, seed=seed, scene=scene, **c))
    return Group(
        np.stack([x.max(0) for x in safe]),
        np.array(sid),
        np.concatenate(safe),
        np.array(scores).reshape(-1, 5, len(ARMS)),
        np.array(times).reshape(-1, 5),
        np.array(ids, dtype=int),
        np.array(layouts),
        np.array(kinds, dtype=str),
        np.array(meta).reshape(-1, 5),
    ), logs


def thresholds(x, pct):
    # Open threshold. Include exactly the same number in each column.
    n = len(x)
    k = n * pct // 100
    ordered = np.sort(x, axis=0)[::-1]
    while k > 0 and np.any(ordered[k - 1] == ordered[k]):
        k -= 1
    t = ordered[k].astype(float)
    assert np.all((x > t).sum(0) == k)
    return t


def calibrate():
    out = []
    counts = []
    for seed in range(3):
        g, log = assemble(seed, CAL, [4, 5])
        counts.extend(log)
        for pct in BUDGETS:
            ts = thresholds(g.safe, pct)
            for j, a in enumerate(ARMS):
                out.append(
                    dict(
                        seed=seed,
                        pct=pct,
                        arm=a,
                        threshold=ts[j],
                        safe=len(g.safe),
                        fp=int((g.safe[:, j] > ts[j]).sum()),
                    )
                )
    write("calibration", out)
    write("calibration_counts", counts)
    print("Frozen thresholds for", len(out), "operating points.")


if __name__ == "__main__":
    calibrate()
