"""Final held-out evaluation after selecting on validation trajectories."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
import torch
from .collect import ROOT, ONSET, SPLITS
from .data import sequence, slices, SEG
from .train import load, cache_base, directory, BATCH
from .model import ARMS, decode

EVAL = ROOT / "eval"
MODES = (*ARMS, "E2shuffle")
GROUPS = (
    "open",
    "fixed",
    "moving_near",
    "moving",
    "cross",
    "swarm",
    "imminent",
    "reverse",
)


@torch.inference_mode()
def predict(d, arm, model, mode="on"):
    shape = d["valid"].shape
    gap = torch.zeros(*shape, 3)
    radar = torch.zeros_like(gap)
    logits = torch.zeros_like(gap)
    for idx in torch.arange(shape[1]).split(BATCH):
        state = {}
        for j, b in enumerate(slices(d, idx)):
            if arm == "E0":
                out = b["base"]
            else:
                flag = "shuffle" if arm == "E2shuffle" else mode
                out, state = model(b, b["base"], state, flag)
            pred, g, logit = decode(out, b["dist"])
            t = slice(j * SEG, j * SEG + len(out))
            gap[t, idx] = g.clamp(0, 0.5)
            radar[t, idx] = (pred.clamp(0, 1) - b["radar"]).abs().mean(-2)
            logits[t, idx] = logit
    assert all(v.isfinite().all() for v in (gap, radar, logits))
    return (gap - d["gap"]).abs(), radar, logits, gap


def calibrate(d, pred):
    threshold = []
    for i in range(3):
        use = d["near"] & d["mask"][..., i] & (d["gap"][..., i] > 0.005)
        threshold.append(torch.quantile(pred[2][..., i][use], 0.95))
    return torch.stack(threshold)


def groups(d, split):
    n = SPLITS[split][1]
    scene = torch.arange(d["valid"].shape[1]) // (n * 4)
    assert scene.max() == (1 if split == "reverse" else 5)
    if split == "reverse":
        yield "reverse", d["small"]
    else:
        dyn = scene >= 4
        yield "open", d["near"] & ((scene == 0) | (scene == 2))
        yield "fixed", d["near"] & ((scene == 1) | (scene == 3))
        yield "moving_near", d["near"] & dyn
        yield "moving", d["small"] & dyn
        yield "cross", d["small"] & (scene == 4)
        yield "swarm", d["small"] & (scene == 5)
        yield "imminent", d["small"] & dyn & (d["gap"][..., 1] < 0.1)


def totals(d, split, pred, threshold):
    ae, radar, logits, gap = pred
    n = SPLITS[split][1]

    def per_map(t):
        return t.double().sum(0).reshape(-1, n, 4, 3).sum((0, 2))

    stats = {}
    contact = d["gap"] <= 0.005
    alarm = logits >= threshold
    for group, selected in groups(d, split):
        include = selected[..., None] & d["mask"]
        echo = selected[..., None] & d["echo_mask"]

        def masked(v):
            return per_map(v * include)

        stats[group] = dict(
            n=per_map(include),
            error=masked(ae),
            signed=masked(gap - d["gap"]),
            radar_n=per_map(echo),
            radar=per_map(echo * radar),
            pos=masked(contact),
            tp=masked(contact & alarm),
            fp=masked(~contact & alarm),
            over=masked((gap - d["gap"]) > 0.02),
        )
    return stats


def events(test, rev, p, q):
    n = rev["valid"].shape[1]
    assert torch.equal(test["raw"][: ONSET + 1, -n:], rev["raw"][: ONSET + 1])
    # Identical observation histories must give equal forecasts at onset.
    both = rev["mask"][ONSET, :, 1] & test["mask"][ONSET, -n:, 1]
    torch.testing.assert_close(
        p[3][ONSET, -n:, 1][both], q[3][ONSET, :, 1][both], atol=1e-5, rtol=1e-5
    )
    valid = test["mask"][:, -n:, 1] & rev["mask"][..., 1] & rev["small"][ONSET]
    ids = slice(ONSET - 5, ONSET + 21)
    x = p[0][:, -n:, 1]
    y = q[0][..., 1]
    return torch.stack((valid.sum(-1), (x * valid).sum(-1), (y * valid).sum(-1)), 1)[
        ids
    ]


@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1)
    base = load("E0", seed)
    val, test, reverse = [sequence(split, seed) for split in ("val", "test", "reverse")]
    for d in (val, test, reverse):
        cache_base(base, d)
    records = {}
    for arm in MODES:
        name = arm[:2]
        model = None if arm == "E0" else load(name, seed)
        path = directory(name, seed)
        meta = json.loads((path / "done.json").read_text())
        with (path / "curve.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert (
            int(min(rows, key=lambda r: float(r["val_gap3"]))["epoch"])
            == meta["selected"]
        )
        v = predict(val, arm, model)
        if name == arm:
            mask = val["near"] & val["mask"][..., 1]
            assert abs(float(v[0][..., 1][mask].mean()) - meta["mae"]) < 1e-6
        threshold = calibrate(val, v)
        a = predict(test, arm, model)
        b = predict(reverse, arm, model)
        summary = {
            **totals(test, "test", a, threshold),
            **totals(reverse, "reverse", b, threshold),
        }
        records[arm] = dict(
            stats=summary, event=events(test, reverse, a, b), threshold=threshold
        )
        print(
            seed,
            arm,
            summary["moving"]["error"].sum(0) / summary["moving"]["n"].sum(0),
            flush=True,
        )
        if arm == "E2":
            for flag in ("off", "freeze"):
                for idx in torch.arange(test["valid"].shape[1]).split(BATCH):
                    state = {}
                    for x in slices(test, idx):
                        out, state = model(x, x["base"], state, flag)
                        assert torch.equal(out, x["base"])
    EVAL.mkdir(exist_ok=True)
    torch.save(records, EVAL / f"seed{seed}.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, range(3)))
