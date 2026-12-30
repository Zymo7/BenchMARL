"""Train E0, freeze its forecast, and fit independent capacity controls."""

import csv
import json
import time
import os
from concurrent.futures import ProcessPoolExecutor
import torch
from .collect import ROOT
from .data import sequence, slices, SEG
from .model import Base, Residual, ARMS, decode, loss

RUNS = ROOT / "runs"
EPOCHS = 10
BATCH = 192


def directory(arm, seed):
    return RUNS / f"{arm}-{seed}"


def model_for(arm):
    return Base() if arm == "E0" else Residual(arm)


def load(arm, seed):
    model = model_for(arm)
    model.load_state_dict(
        torch.load(
            directory(arm, seed) / "best.pt", map_location="cpu", weights_only=True
        )
    )
    return model.eval()


def detached(state):
    return {k: v.detach() for k, v in state.items()}


@torch.no_grad()
def cache_base(model, d):
    shape = d["valid"].shape
    fixed = torch.zeros(*shape, 8, 9)
    for idx in torch.arange(shape[1]).split(BATCH):
        for j, b in enumerate(slices(d, idx)):
            a = j * SEG
            fixed[a : a + len(b["raw"]), idx] = model(b)
    d["base"] = fixed


@torch.no_grad()
def validate(model, d, arm):
    model.eval()
    total, count = 0.0, 0
    for idx in torch.arange(d["valid"].shape[1]).split(BATCH):
        state = {}
        for b in slices(d, idx):
            if arm == "E0":
                out = model(b)
            else:
                out, state = model(b, b["base"], state)
            gap = decode(out, b["dist"])[1].clamp(0.0, 0.5)
            chosen = b["mask"][..., 1] & b["near"]
            total += (gap[..., 1] - b["gap"][..., 1]).abs()[chosen].sum().item()
            count += int(chosen.sum())
    return total / count


def fit(arm, seed, train, val):
    path = directory(arm, seed)
    path.mkdir(exist_ok=True, parents=True)
    if (path / "done.json").exists():
        return
    torch.manual_seed(16100 + seed)
    model = model_for(arm)
    opt = torch.optim.Adam(model.parameters(), lr=0.004 if arm == "E0" else 0.003)
    gen = torch.Generator().manual_seed(160240 + seed)
    start = time.monotonic()
    best = float("inf")
    epochs = EPOCHS
    with (path / "curve.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "val_gap3", "grad_max", "time"])
        for epoch in range(1, epochs + 1):
            model.train()
            values = []
            norms = []
            if epoch == 8:
                for param in opt.param_groups:
                    param["lr"] *= 0.4
            for idx in torch.randperm(train["valid"].shape[1], generator=gen).split(
                BATCH
            ):
                state = {}
                for b in slices(train, idx):
                    opt.zero_grad(set_to_none=True)
                    if arm == "E0":
                        out = model(b)
                    else:
                        out, state = model(b, b["base"], state)
                        state = detached(state)
                    value = loss(out, b)
                    value.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 3.0, error_if_nonfinite=True
                    )
                    opt.step()
                    values.append(value.item())
                    norms.append(norm.item())
            valid = validate(model, val, arm)
            assert 0 <= valid < 0.5
            if valid < best:
                best = valid
                selected = epoch
                torch.save(model.state_dict(), path / "best.part")
                (path / "best.part").replace(path / "best.pt")
            elapsed = round(time.monotonic() - start, 1)
            writer.writerow(
                [epoch, sum(values) / len(values), valid, max(norms), elapsed]
            )
            f.flush()
            print(time.ctime(), arm, seed, epoch, round(valid, 6), elapsed, flush=True)
    meta = dict(
        arm=arm,
        seed=seed,
        epochs=epochs,
        selected=selected,
        mae=best,
        seconds=elapsed,
        params=sum(p.numel() for p in model.parameters()),
    )
    (path / "done.json").write_text(json.dumps(meta, indent=2))


def run_seed(seed):
    torch.set_num_threads(1)
    train = sequence("train", seed)
    val = sequence("val", seed)
    fit("E0", seed, train, val)
    base = load("E0", seed)
    for d in (train, val):
        cache_base(base, d)
    # On Linux the child processes read the same trajectories via copy-on-write.
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    children = [ctx.Process(target=fit, args=(a, seed, train, val)) for a in ARMS[1:]]
    for p in children:
        p.start()
    for p in children:
        p.join()
        assert p.exitcode == 0, (p.pid, p.exitcode)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(os.environ.get("SEED_WORKERS", "3"))) as pool:
        list(pool.map(run_seed, range(3)))
