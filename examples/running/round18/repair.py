import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import collect as c
from .data import sequence
from .events import BANKS, CAL, TRAIN, VAL
from .offline import forward, retrieve, warnings
from .verify import ROOT, audit

D = ROOT / "G1修正"
NEW = (180401, 180402)


def jobs(banks):
    return [
        (b, s, a)
        for b in banks
        for s in range(3)
        for a in ((6, 7) if b in TRAIN + VAL else (6, 7, 4, 5))
    ]


def pool(fn, items, n=10):
    with ProcessPoolExecutor(n, mp_context=mp.get_context("fork")) as p:
        for x in p.map(fn, items):
            print(x, flush=True)


def data(j):
    b, s, a = j
    d = torch.load(D / "cache" / c.path(j).name, weights_only=True)
    assert (
        d["job"] == j
        and d["maps"] == c.digest(c.layout(b, a))
        and d["model"] == c.actor_for("prefix", s)[1]
    )
    z = sequence(d, s)
    z["raw"] = z["raw"].float()
    return d, z


@torch.inference_mode()
def reproduce(j):
    d, z = data(j)
    old = retrieve(j)
    names = ["E0", "E2", "R0", "M0_1"]
    idx = [list(old["arms"]).index(a) for a in names]
    scores = torch.stack([forward(a, j[1], z, False)[1] for a in names], -1)
    r = warnings(d, z, scores.numpy(), j[2])
    for k in ["ids", "times"]:
        np.testing.assert_array_equal(old[k], r[k])
    err = max(
        np.max(np.abs(old[k][..., idx] - r[k]), initial=0) for k in ["events", "safe"]
    )
    assert err <= 1e-5, err
    return j, err


def collect(banks):
    c.CACHE = D / "cache"
    pool(c.run, jobs(banks), 14)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
    if sys.argv[1] == "old":
        c.CACHE = D / "cache"
        j = (180101, 0, 6)
        print(c.run(j), reproduce(j), flush=True)
        collect(TRAIN + VAL + CAL)
        pool(reproduce, jobs(CAL), 6)
    else:
        assert not set(NEW) & set(BANKS)
        assert json.loads((D / "old_decision.json").read_text())["proceed"]
        seen = {c.digest(c.layout(b, a)) for b in BANKS for a in (4, 5)}
        maps = {f"{b}-{a}": c.digest(c.layout(b, a)) for b in NEW for a in (4, 5)}
        assert len(set(maps.values())) == 4 and not seen.intersection(maps.values())
        (D / "new_maps.json").write_text(json.dumps(maps, indent=2))
        collect(NEW)
