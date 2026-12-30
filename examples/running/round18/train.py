"""Offline fitting on disjoint reverse banks. Shared read-only data via fork."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from ..round16.model import decode, loss
from .data import read, sequence
from .events import CAL, TRAIN, VAL
from .model import ARMS, Predictor
from .verify import ROOT

RUNS = ROOT / "runs"
QS = ROOT / "quantiles.json"
BATCH = 256
DATA = {}


def frozen(seed, arm):
    model = Predictor(arm, json.loads(QS.read_text())[str(seed)])
    path = RUNS / f"{arm}-{seed}"
    assert json.loads((path / "done.json").read_text())["epochs"] == 10
    model.load_state_dict(
        torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    )
    return model.eval()


def quantiles(seed):
    parts = []
    for bank in CAL:
        d = sequence(read((bank, seed, 6)), seed)
        pred = (d["dist"][:-1] + 0.1 * d["base"][:-1, ..., 0]).clamp(0, 1)
        chosen = (d["raw"][1:, :, 60:68] > 0) & d["valid"][1:, :, None]
        parts.append(((d["dist"][1:] - pred) * 10).abs().clamp_max(2)[chosen])
    values = torch.quantile(torch.cat(parts), torch.tensor([0.5, 0.75, 0.9]))
    return dict(zip(("50", "75", "90"), values.tolist()))


def prepare(banks, seed, scenes=(6, 7)):
    assert set(banks) <= set(TRAIN + VAL)
    result = []
    for bank in banks:
        for scene in scenes:
            d = sequence(read((bank, seed, scene)), seed)
            result.append(
                {
                    k: v
                    for k, v in d.items()
                    if k
                    in (
                        "raw",
                        "dist",
                        "base",
                        "gap",
                        "valid",
                        "mask",
                        "echo_mask",
                        "near",
                        "radar",
                    )
                }
            )
    return {k: torch.cat([d[k] for d in result], 1) for k in result[0]}


def segments(d, gen=None):
    sizes = d["valid"].sum(0)
    order = (
        torch.arange(len(sizes))
        if gen is None
        else torch.randperm(len(sizes), generator=gen)
    )
    for indices in order.split(BATCH):
        for start in range(0, 200, 32):
            # Drop completed columns at segment boundaries. No reordering in a segment.
            keep = sizes[indices] > start
            indices = indices[keep]
            if not len(indices):
                break
            stop = min(start + 32, int(sizes[indices].max()))
            b = {k: v[start:stop].index_select(1, indices) for k, v in d.items()}
            b["raw"] = b["raw"].float()
            yield start, keep, b


def carry(s, keep):
    if isinstance(s, dict):
        return {k: carry(v, keep) for k, v in s.items()}
    return s.detach()[keep] if torch.is_tensor(s) else s


@torch.no_grad()
def validate(model, d):
    model.eval()
    total = count = 0
    state = {}
    for t, keep, b in segments(d):
        out, state = model(b, b["base"], carry(state, keep) if t else {})
        gap = decode(out, b["dist"])[1].clamp(0, 0.5)
        mask = b["mask"][..., 1] & b["near"]
        total += (gap[..., 1] - b["gap"][..., 1]).abs()[mask].double().sum().item()
        count += int(mask.sum())
    return total / count


def fit(job):
    seed, arm = job
    path = RUNS / f"{arm}-{seed}"
    if (path / "done.json").exists():
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(18100 + seed)
    model = Predictor(arm, json.loads(QS.read_text())[str(seed)])
    train, val = DATA[seed]
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(180240 + seed)
    best = float("inf")
    tic = time.monotonic()
    with (path / "curve.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "val_gap3", "grad_max", "elapsed"])
        for epoch in range(1, 11):
            model.train()
            if epoch == 8:
                opt.param_groups[0]["lr"] *= 0.4
            values = []
            norms = []
            state = {}
            for t, keep, b in segments(train, gen):
                opt.zero_grad(set_to_none=True)
                out, state = model(b, b["base"], carry(state, keep) if t else {})
                v = loss(out, b)
                v.backward()
                norms.append(
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 3.0, error_if_nonfinite=True
                        )
                    )
                )
                opt.step()
                values.append(v.item())
            score = validate(model, val)
            assert 0 <= score < 0.5
            if score < best:
                best = score
                selected = epoch
                torch.save(model.state_dict(), path / "best.pt")
            elapsed = round(time.monotonic() - tic, 2)
            w.writerow([epoch, sum(values) / len(values), score, max(norms), elapsed])
            f.flush()
            print(time.ctime(), seed, arm, epoch, score, elapsed, flush=True)
    (path / "done.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                arm=arm,
                epochs=10,
                selected=selected,
                mae=best,
                params=sum(p.numel() for p in model.parameters()),
                seconds=elapsed,
            ),
            indent=2,
        )
    )


def smoke():
    b = prepare(TRAIN[:1], 0, (6,))
    _, _, batch = next(segments(b))
    for arm in ARMS:
        model = Predictor(arm, {"50": 0.01, "75": 0.05, "90": 0.1})
        y, _ = model(batch, batch["base"], {})
        v = loss(y, batch)
        v.backward()
        assert torch.isfinite(v) and all(
            p.grad.isfinite().all() for p in model.parameters()
        )
        sub = {k: x[:8] for k, x in batch.items()}
        # Prefix invariance checks that future observations cannot affect earlier reads.
        torch.testing.assert_close(y[:8], model(sub, sub["base"], {})[0])
    print("Forward, gradient and causal prefix OK for", len(ARMS), "arms")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        with ProcessPoolExecutor(3) as pool:
            q = dict(enumerate(pool.map(quantiles, range(3))))
        QS.write_text(json.dumps(q, indent=2))
        for s in range(3):
            DATA[s] = prepare(TRAIN, s), prepare(VAL, s)
            print("ready", s, flush=True)
        jobs = [(s, a) for a in ARMS for s in range(3)]
        with ProcessPoolExecutor(
            int(os.getenv("WORKERS", "18")), mp_context=mp.get_context("fork")
        ) as pool:
            list(pool.map(fit, jobs))
