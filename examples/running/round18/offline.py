"""Evaluate CAL first, then lock the selection and run the confirmation banks."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from ..round16.model import decode
from ..round16.train import load
from ..round16_5.events import leads, spans, thresholds
from .data import read, sequence
from .events import CAL, TEST
from .model import ARMS, CANDIDATES
from .oracle import oracle
from .rules import effective_rank
from .train import frozen
from .verify import ROOT

SCORES = ROOT / "scores"
LOCK = ROOT / "selection.json"
NAMES = ("E0", "E1", "E2", "E3", "E4") + ARMS
WINDOWS = {
    "pre": (22, 32),
    "early5": (32, 37),
    "next10": (37, 47),
    "late": (47, 62),
    "primary": (32, 47),
    "post30": (32, 62),
    "full": (0, 200),
}
STAT = (
    "n",
    "open",
    "weight",
    "abs_e",
    "eta",
    "norm",
    "rank",
    "nrank",
    "cos",
    "ncos",
    "lam",
    *(f"sector{i}" for i in range(8)),
    *(f"e_bin{i}" for i in range(201)),
)


def file(job):
    return SCORES / ("%d-%d-%d.npz" % job)


def names(seed):
    return NAMES + (("oracle",) if seed == 0 else ())


def trace_row(w, z, live, anchor):
    g = z["g"] * live[:, None]
    opened = g > 0
    hit = z["e"].abs()[opened]
    # Deterministic 1/32 subsample for SVD only. Rotate across agents by map.
    idx = torch.arange(len(w))
    sub = live & (idx % 32 == ((idx // 32) % 4))
    rank = effective_rank(w[sub])
    norm = w.norm(dim=(1, 2))
    sim = torch.zeros_like(norm)
    cos_ok = torch.zeros_like(live)
    if anchor is not None:
        cos_ok = live & (norm > 0) & (anchor.norm(dim=(1, 2)) > 0)
        sim = torch.nn.functional.cosine_similarity(w.flatten(1), anchor.flatten(1))
    stats = [
        live.sum(),
        opened.sum(),
        g.sum(),
        hit.sum(),
        z["eta"][opened].abs().sum(),
        norm[live].sum(),
        rank.sum(),
        sub.sum(),
        sim[cos_ok].sum(),
        cos_ok.sum(),
        z["lam"][live].sum(),
    ]
    bins = (hit * 100).round().long().bincount(minlength=201)
    return torch.cat([torch.stack(stats).double(), opened.sum(0), bins])


def forward(arm, seed, b, trace):
    if arm.startswith("E"):
        y = b["base"]
        if arm != "E0":
            y, _ = load(arm, seed)(b, y, {})
        gap, logit = decode(y, b["dist"])[1:]
        return gap.clamp(0, 0.5), logit[..., 2], None
    model = frozen(seed, arm)
    raw = b["raw"]
    mem = model.memory
    keys = mem.keys(raw[..., :16])
    state = {}
    values = []
    info = []
    anchor = None
    for i, row in enumerate(raw.unbind()):
        log = trace and 22 <= i < 62
        r, state, z = mem(
            row[:, :16],
            row,
            state,
            base=b["base"][i, ..., 0],
            gain=model.gain[0],
            dist=b["dist"][i],
            key=keys[i],
            trace="fast" if log else False,
        )
        values.append(r)
        if log:
            if i == 31:
                anchor = state["W"]
            info.append(trace_row(state["W"], z, b["valid"][i], anchor))
    y = b["base"] + torch.stack(values)[..., None] * model.gain
    gap, logit = decode(y, b["dist"])[1:]
    return gap.clamp(0, 0.5), logit[..., 2], torch.stack(info) if info else None


def warnings(d, b, scores, scene):
    start = 33 if scene >= 6 else 0
    length = b["valid"].sum(0).view(256, 4).numpy()
    near = b["near"].view(-1, 256, 4).numpy()
    scores = scores.reshape(-1, 256, 4, scores.shape[-1])
    safe, events, times, ids = [], [], [], []
    for i, f in enumerate(d["first"].numpy()):
        for a in range(4):
            for lo, hi in spans(
                near[:, i, a], length[i, a], f, int(d["duration"][i]), start
            ):
                safe.append(scores[lo:hi, i, a].max(0))
        who = d["who"][i, :, 2].numpy() & (length[i] == f)
        if f - 5 >= start and who.any():
            events.append(scores[f - 5 : f, i][:, who].max(1))
            times.append(leads(int(d["phase"][i])))
            ids.append(
                (i, f, int(d["phase"][i]), sum(1 << a for a in np.flatnonzero(who)))
            )
    return dict(
        safe=np.array(safe),
        events=np.array(events).reshape(-1, 5, scores.shape[-1]),
        times=np.array(times).reshape(-1, 5),
        ids=np.array(ids).reshape(-1, 4),
    )


@torch.inference_mode()
def score(job):
    tic = time.monotonic()
    bank, seed, scene = job
    if bank in TEST:
        assert LOCK.exists()
    else:
        assert bank in CAL
    if file(job).exists():
        return job, "cached"
    d = read(job)
    if scene >= 6:
        paired = read((bank, seed, scene - 2))
        assert paired["maps"] == d["maps"]
        assert torch.equal(paired["features"][:33], d["features"][:33])
        del paired
    b = sequence(d, seed)
    b["raw"] = b["raw"].float()
    mask = b["mask"]
    near = mask & b["small"][..., None]

    def by_map(x):
        return x[32:47, :, 1].reshape(15, 256, 4).double().sum((0, 2))

    def windows(x):
        return torch.stack(
            [x[lo:hi].double().sum((0, 1)) for lo, hi in WINDOWS.values()]
        )

    logs, stats, errors, totals, curves = [], [], [], [], []
    for a in names(seed):
        if a == "oracle":
            gap, logit = oracle(d, job, b)
        else:
            gap, logit, trace = forward(a, seed, b, scene >= 6)
            if trace is not None:
                stats.append(trace)
        assert gap.isfinite().all() and logit.isfinite().all()
        logs.append(logit)
        err = (gap - b["gap"]).abs()
        errors.append(by_map(err * near))
        totals.append(torch.stack((windows(err * near), windows(err * mask))))
        curves.append((err * near)[22:62, :, 1].double().sum(1))
    out = dict(
        arms=names(seed),
        job=job,
        errors=torch.stack(errors).numpy(),
        n=by_map(near).numpy(),
        totals=torch.stack(totals).numpy(),
        counts=torch.stack((windows(near), windows(mask))).numpy(),
        curves=torch.stack(curves).numpy(),
        nc=near[22:62, :, 1].sum(1).numpy(),
        stats=torch.stack(stats).numpy() if stats else np.array([]),
        **warnings(d, b, torch.stack(logs, -1).numpy(), scene),
    )
    assert np.array_equal(
        out["errors"][NAMES.index("R0")], out["errors"][NAMES.index("T0")]
    )
    with file(job).with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **out)
    file(job).with_suffix(".part").replace(file(job))
    return job, round(time.monotonic() - tic, 2)


def retrieve(job):
    with np.load(file(job)) as f:
        assert tuple(f["job"]) == job and tuple(f["arms"]) == names(job[1])
        return dict(f)


def lock():
    data = {}
    scores = []
    for seed in range(3):
        rows = [retrieve((bank, seed, 6)) for bank in CAL]
        scores.append(
            sum(r["errors"][: len(NAMES)].sum(1) for r in rows)
            / sum(r["n"].sum() for r in rows)
        )
        safe = np.concatenate(
            [retrieve((bank, seed, sc))["safe"] for bank in CAL for sc in (4, 5)]
        )
        cuts = thresholds(safe, 5)
        data[str(seed)] = dict(
            cuts=dict(zip(names(seed), cuts.tolist())),
            n=len(safe),
            fp=int((safe[:, 0] > cuts[0]).sum()),
        )
    mae = dict(zip(NAMES, np.mean(scores, 0).tolist()))
    choice = {
        "best": CANDIDATES,
        "timing": ["R0", "T0", "T2", "T5", "T7"],
        "direction": ["R0", "D0", "D2", "D8"],
        "magnitude": ["R0", "M3", "M7"]
        + [a for a in ARMS if a.startswith(("M0", "M4"))],
        "M4": [a for a in ARMS if a.startswith("M4")],
        "M0": [a for a in ARMS if a.startswith("M0")],
    }
    selected = {k: min(v, key=mae.get) for k, v in choice.items()}
    result = dict(cal_mae=mae, selected=selected, calibration=data)
    if LOCK.exists():
        assert json.loads(LOCK.read_text()) == result
    else:
        LOCK.write_text(json.dumps(result, indent=2))
    print("CAL locked", selected, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    SCORES.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(score((CAL[0], 0, 6)))
    else:
        for split in (CAL, TEST):
            jobs = [(b, s, c) for b in split for s in range(3) for c in (6, 7, 4, 5)]
            with ProcessPoolExecutor(
                int(os.getenv("WORKERS", "14")), mp_context=mp.get_context("fork")
            ) as pool:
                for f in as_completed(pool.submit(score, j) for j in jobs):
                    print(time.ctime(), f.result(), flush=True)
            if split == CAL:
                lock()
        from .summary import summarize

        summarize()
