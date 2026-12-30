"""Independent outcome, first-action and timing audits."""

from collections import defaultdict
import numpy as np
from .run import ARMS, FRESH, file, blocks
from .analysis import read, write


def audit():
    events = {
        (int(r["bank"]), int(r["seed"]), int(r["scene"]), int(r["map"])): r
        for r in read("episodes")
    }
    assert len(events) == len(blocks()) * 256
    checks = defaultdict(list)
    for b in blocks():
        bank, seed, scene = b
        for a in ARMS:
            with np.load(file(b, a)) as z:
                y = z["outcome"]
                mask = z["actions"]
                changed = (mask & 4) != 0
                first = np.where(changed.any((0, 2)), changed.any(2).argmax(0) + 1, -1)
                assert np.array_equal(y == 1, z["hits"].any(1))
                assert (z["duration"][y == 2] == 200).all()
                assert np.array_equal(
                    y, [int(events[b + (i,)][a]) for i in range(len(y))]
                )
                if a == "A0":
                    start = first
                    time = z["first_time"]
                    phase = z["first_phase"]
                    base = y
                else:
                    # First alarm always matches. Clipping may suppress an entire correction.
                    if not np.array_equal(start, first):
                        print(
                            "First effective action differs",
                            b,
                            a,
                            int((start != first).sum()),
                        )
        if scene not in (4, 5):
            continue
        for i in range(256):
            r = events[b + (i,)]
            prefix = ("new_" if bank in FRESH else "") + (
                "cross" if scene == 4 else "swarm"
            )
            assert int(r["A2"]) == (
                0 if "0" in (r["L"], r["R"]) else 2 if "2" in (r["L"], r["R"]) else 1
            )
            if base[i] == 1:
                lead = (time[i] - start[i]) * 100 + min(5, phase[i]) * 20
                label = (
                    "no_action_before_contact"
                    if start[i] < 0 or start[i] > time[i]
                    else "under_200"
                    if lead < 200
                    else "200_399"
                    if lead < 400
                    else "400_or_more"
                )
            else:
                label = "safe_success" if base[i] == 0 else "safe_timeout"
            checks[prefix, label].append(r)
    rows = []
    for (g, k), rr in checks.items():
        for a in ("A1", "A2", "best"):
            rows.append(
                dict(
                    group=g,
                    window=k,
                    arm=a,
                    n=len(rr),
                    success=sum(r[a] == "0" for r in rr),
                    hit=sum(r[a] == "1" for r in rr),
                    timeout=sum(r[a] == "2" for r in rr),
                )
            )
    write("timing", rows)
    for pair in read("pairs"):
        if pair["seed"] != "all":
            continue
        rec = next(
            v
            for v in read("results")
            if v["group"] == pair["group"]
            and v["arm"] == pair["arm"]
            and v["seed"] == "all"
        )
        for letter, k in zip("SCT", ["success", "collision", "timeout"]):
            assert sum(int(pair[label + letter]) for label in "SCT") == int(rec[k])
    print("All raw outcomes, team counts and paired transitions verified.")


if __name__ == "__main__":
    audit()
