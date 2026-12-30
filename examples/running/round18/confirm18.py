"""Independent, locked round 18 readout confirmation."""

import numpy as np
from .interventions import events, recur
from .probe18 import net
from .model import GRID
from ..round16.data import past
from .gap_explore import readout
from .offline import forward

import json
import sys
import torch
from . import repair as rp
from .gap_explore import CHECK, X, features, head, inputs, load
from .repair import D, BANKS, NEW, c, pool, jobs
from .verify import ROOT

Y = ROOT / "G1独立确认"
BANK = tuple(range(180501, 180506))


def setup():
    torch.set_num_threads(1)
    rp.D = Y
    c.CACHE = Y / "cache"


def collect():
    rp.audit()
    seen = set()
    hashes = {}
    for b in BANKS + NEW + CHECK + BANK:
        for sc in (4, 5):
            a = c.layout(b, sc)
            ids = {v.tobytes() for v in a.numpy()}
            if b in BANK:
                assert len(ids) == 256 and not ids.intersection(seen)
                assert torch.equal(a, c.layout(b, sc + 2))
                hashes[f"{b}-{sc}"] = c.digest(a)
            seen.update(ids)
    (Y / "maps.json").write_text(json.dumps(hashes, indent=2))
    seq = jobs(BANK)
    print(c.run(seq[0]), flush=True)
    d, z = rp.data(seq[0])
    assert not d["verifiable"][0].any() and z["raw"].isfinite().all()
    pool(c.run, seq[1:], 18)


if __name__ == "__main__" and sys.argv[1] == "collect":
    setup()
    collect()

CONTROLS = ["R0", "D0", "D5", "D8", "C_abc", "M4_0.3"] + [f"M0_{a:g}" for a in GRID]
WINDOWS = dict(
    main=(32, 47),
    late=(47, 62),
    pre=(22, 32),
    early=(32, 37),
    next10=(37, 47),
    onset=(32, 33),
    after=(33, 37),
    full=(0, 200),
)


def path(j):
    return Y / ("%d-%d-%d.npz" % j)


def recent(z, m):
    raw, dist = z["raw"], z["dist"]
    keys = torch.nn.functional.normalize(m.key(raw[..., :16]).tanh(), dim=-1, eps=1e-4)
    prior = past(keys, 1)
    prior[0] = 0
    forecast = past((dist + 0.1 * z["base"][..., 0]).clamp(0, 1), 1)
    e = ((dist - forecast) / 0.1).clamp(-2, 2)
    q = raw[..., 60:68]
    ctx = torch.stack((e.abs(), dist, q, raw[..., 68:76], raw[..., 52:60]), -1)
    rate = (m.gates(ctx) + m.bias).sigmoid()[..., 1]
    return (
        (prior.unsqueeze(-1) * (rate * (q > 0) * e).unsqueeze(-2)).clamp(-1, 1)
        * keys.unsqueeze(-1)
    ).sum(-2)


@torch.inference_mode()
def score(j):
    bank, s, sc = j
    d, z = rp.data(j)
    raw, dist, base = z["raw"], z["dist"], z["base"]
    m = load("E2", s)
    r, _ = recur(z, m, "B", 0)
    rays = 1 - raw[..., 20:52]
    x, h, g, b, risk = readout(
        raw, base, dist, r, m, [rays, past(rays, 1), past(rays, 2)]
    )
    pred = {"E0": g, "B": b}
    for a in ("dynamic", "static"):
        model = head(x.size(-1) + 2)
        model.load_state_dict(torch.load(X / f"{a}-{s}.pt", weights_only=True))
        pred[a] = (b if a == "dynamic" else g) + 0.02 * model(
            features(x, h, a)
        ).squeeze(-1)
        if a == "dynamic":
            pred["off"] = g + 0.02 * model(features(x, h, "static")).squeeze(-1)
    if sc == 6:
        for a in CONTROLS:
            pred[a] = forward(a, s, z, False)[0][..., 1]
    rawrisk = base[..., 8] - 25 * (dist - 0.12)

    def alarm(v, alpha=1.5):
        return (rawrisk + alpha * m.gain[8] * v).amax(-1)

    logs = {"E0": risk[..., 0], "dynamic": risk[..., 1], "B": alarm(r, 1)}
    assert torch.equal(alarm(0.0), logs["E0"]) and torch.equal(
        alarm(r), logs["dynamic"]
    )
    if sc == 6:
        logs.update(
            shuffle=alarm(r.roll(3, -1)), negative=alarm(-r), recent=alarm(recent(z, m))
        )
        mlp = net("mlp")
        mlp.load_state_dict(
            torch.load(D / "valid_models" / f"mlp-{s}.pt", weights_only=True)["state"]
        )
        logs["mlp"] = mlp(raw)[..., 8]
    scores = torch.stack(list(logs.values()), -1)
    assert scores.isfinite().all()
    ev = events(d, z, scores.numpy(), sc)
    mask = z["mask"][..., 1] & z["small"]

    def reduce(t):
        return torch.stack(
            [
                t[i:k].double().reshape(k - i, 256, 4).sum((0, 2))
                for i, k in WINDOWS.values()
            ]
        ).numpy()

    mae = np.stack(
        [
            reduce((p.clamp(0, 0.5) - z["gap"][..., 1]).abs() * mask)
            for p in pred.values()
        ]
    )
    assert np.isfinite(mae).all()
    if j == jobs(BANK)[0]:
        ref = inputs({k: v[:47, :32] for k, v in z.items()}, m)
        for t, u in zip(ref, (x, h, g, b, risk)):
            torch.testing.assert_close(t, u[:47, :32], atol=1e-5, rtol=1e-5)
    np.savez_compressed(
        path(j), names=list(logs), gapnames=list(pred), n=reduce(mask), mae=mae, **ev
    )
    return j, len(ev["ids"])


if __name__ == "__main__" and sys.argv[1] == "score":
    setup()
    seq = jobs(BANK)
    print(score(seq[0]), flush=True)
    import time

    for bank in BANK:
        part = [j for j in seq[1:] if j[0] == bank]
        for _ in range(300):
            if all(c.path(j).exists() for j in part):
                break
            time.sleep(2)
        pool(score, part, 10)
