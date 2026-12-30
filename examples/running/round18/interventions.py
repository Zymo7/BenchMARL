"""Round 18 frozen recurrence and paired diagnostic branches."""

import json
import sys

import numpy as np
import torch

from benchmarl.models.navigation_memory import bounded_write

from ..round16.model import decode
from ..round16.train import load
from ..round16_5.events import leads, spans
from .probe18 import ARMS, cutoff, features, inputs, motion, net
from .repair import CAL, NEW, TRAIN, D, data, jobs, pool


def recur(z, m, arm, cut, scale=None, rate=None):
    raw, dist = z["raw"], z["dist"]
    keys = torch.nn.functional.normalize(m.key(raw[..., :16]).tanh(), dim=-1, eps=1e-4)
    v, _, matched = motion(raw, cut)
    p = torch.zeros_like(keys[0])
    w = raw.new_zeros(raw.size(1), 16, 8)
    prev = dist[0]
    readings = []
    details = []
    for t, key in enumerate(keys.unbind()):
        row = raw[t]
        e = ((dist[t] - prev) / 0.1).clamp(-2, 2)
        q = row[:, 60:68]
        ctx = torch.stack((e.abs(), dist[t], q, row[:, 68:76], row[:, 52:60]), -1)
        k, a = (m.gates(ctx) + m.bias).sigmoid().unbind(-1)
        keep = w * k[:, None]
        val = e
        if arm == "S":
            val = -e
        if arm == "D":
            val = v[t] * scale
        if arm == "M":
            a = torch.full_like(a, rate)
        gate = q > 0
        if arm in ("T", "D"):
            gate = gate & matched[t]
        if arm == "E2":
            gate = torch.ones_like(gate)
        inc = p[:, :, None] * (a * gate * val)[:, None]
        if arm == "E2":
            w = keep + inc
        else:
            w = bounded_write(keep, torch.ones_like(a), inc.clamp(-1, 1))

        def query(x):
            return (x * key[:, :, None]).sum(1)

        r = query(w)
        readings.append(r)
        if arm in ("E2", "B"):
            alt = (
                keep
                if arm == "E2"
                else bounded_write(keep, torch.ones_like(a), -inc.clamp(-1, 1))
            )
            details.append(
                torch.stack(
                    [
                        e,
                        a,
                        k,
                        v[t],
                        matched[t],
                        query(alt),
                        query(inc),
                        inc.norm(dim=1),
                        (w - keep).norm(dim=1),
                        (p * key).sum(1, keepdim=True).expand_as(e),
                    ],
                    -1,
                )
            )
        else:
            details.append(torch.stack([inc.norm(dim=1), (w - keep).norm(dim=1)], -1))
        prev = (dist[t] + 0.1 * (z["base"][t, ..., 0] + m.gain[0] * r)).clamp(0, 1)
        p = key
    return torch.stack(readings), torch.stack(details)


@torch.inference_mode()
def scales(s):
    m = load("E2", s)
    cut = cutoff(s)
    energy = 0
    for b in TRAIN:
        for sc in (6, 7):
            d, z = data((b, s, sc))
            _, tr = recur(z, m, "B", cut)
            e, a, _, v, matched = tr[..., :5].unbind(-1)
            mask = z["valid"][..., None] & (z["raw"][..., 60:68] > 0)
            energy = energy + (
                torch.stack(
                    (
                        e.square() * matched,
                        v.square() * matched,
                        e.square(),
                        (e * a).square(),
                    ),
                    -1,
                )
                * mask[..., None]
            ).double().sum((0, 1))
            del z, d, tr
    x, y, u, w = energy.T
    cfg = dict(
        cut=cut,
        scale=(x / y.clamp_min(1e-10)).sqrt().tolist(),
        rate=(w.sum() / u.sum().clamp_min(1e-10)).sqrt().item(),
    )
    (D / f"scale{s}.json").write_text(json.dumps(cfg, indent=2))
    return s, cfg


def events(d, z, scores, sc):
    length = z["valid"].sum(0).view(256, 4).numpy()
    near = z["near"].reshape(200, 256, 4).numpy()
    start = 33 if sc >= 6 else 0
    scores = scores.reshape(200, 256, 4, -1)
    safe = []
    ids = []
    ev = []
    times = []
    sid = []
    for i, f in enumerate(d["first"].numpy()):
        for a in range(4):
            for lo, hi in spans(
                near[:, i, a], length[i, a], f, int(d["duration"][i]), start
            ):
                safe.append(scores[lo:hi, i, a].max(0))
                sid.append((i, a, lo, hi))
        who = d["who"][i, :, 2].numpy() & (length[i] == f)
        if f - 5 >= start and who.any():
            ev.append(scores[f - 5 : f, i][:, who].max(1))
            times.append(leads(int(d["phase"][i])))
            ids.append(i)
    return dict(
        safe=np.array(safe),
        sid=np.array(sid),
        ev=np.array(ev).reshape(-1, 5, scores.shape[-1]),
        times=np.array(times).reshape(-1, 5),
        ids=np.array(ids, dtype=int),
    )


def path(j):
    return D / "results" / ("%d-%d-%d.npz" % j)


@torch.inference_mode()
def score(j):
    b, s, sc = j
    d, z = data(j)
    old = b in CAL
    cfg = json.loads((D / f"scale{s}.json").read_text())
    cfg["scale"] = torch.tensor(cfg["scale"])
    m = load("E2", s)
    base = z["base"]
    dist = z["dist"]
    risk = base[..., 8] - 25 * (dist - 0.12)
    gap = dist - 0.1 + 0.1 * base[..., 4]
    logs = {}
    errors = {}
    flips = {}
    norms = {}
    echo = {}
    focus = z["mask"][..., 1] & z["small"]

    def add(name, r, alpha=1.0):
        adjusted = risk + alpha * m.gain[8] * r
        logs[name] = adjusted.amax(-1)
        errors[name] = (
            (gap + 0.1 * m.gain[4] * r).amin(-1).clamp(0, 0.5) - z["gap"][..., 1]
        ).abs()
        flips[name] = float(
            (adjusted.argmax(-1) != risk.argmax(-1))[z["valid"]].float().mean()
        )

    add("E0", 0.0)
    r, tr = recur(z, m, "E2", cfg["cut"])
    add("E2", r)
    if old:
        out, _ = m(z, base, {})
        torch.testing.assert_close(
            decode(out, dist)[2][..., 2], logs["E2"], atol=1e-5, rtol=0
        )
        out[..., 3:6] = base[..., 3:6]
        torch.testing.assert_close(
            decode(out, dist)[2][..., 2], logs["E2"], atol=1e-5, rtol=0
        )
        add("riskOff", r, 0.0)
        assert torch.equal(logs["riskOff"], logs["E0"])
        for name, alpha in [("half", 0.5), ("high", 1.5)]:
            add(name, r, alpha)
        add("retained", tr[..., 5])
        add("current", tr[..., 6])
        torch.testing.assert_close(tr[..., 5] + tr[..., 6], r)
        recent, _ = m.delta(z, base, {}, "recent_only")
        add("recent", recent)
        xx = inputs(d, z, cfg["cut"])
        valid = z["echo_mask"][..., 0]
        y = ((z["radar"][..., 0] - (dist + 0.1 * base[..., 0]).clamp(0, 1)) * 10).clamp(
            -2, 2
        )
        echo["E0"] = float(y[valid].abs().mean())
        for a in ARMS:
            model = net(a)
            state = torch.load(D / "valid_models" / f"{a}-{s}.pt", weights_only=True)
            model.load_state_dict(state["state"])
            pred = model(features(xx, a))
            logs[a] = pred[..., 8]
            echo[a] = float((pred[..., :8] - y)[valid].abs().mean())
        if sc == 6:
            # Only retain the event window of valid trajectories, separate from training.
            ix = z["valid"][31:47].nonzero()
            t, i = ix.T
            t = t + 31
            np.savez_compressed(
                D / "results" / ("trace-%d-%d.npz" % (b, s)),
                tick=t.numpy(),
                agent=i.numpy(),
                risk=risk[t, i].numpy(),
                gap=gap[t, i].numpy(),
                read=r[t, i].numpy(),
                quality=z["raw"][t, i, 60:68].numpy(),
                trace=tr[t, i].numpy(),
            )
    else:
        for arm in ("B", "T", "D", "S", "M"):
            r, tr = recur(z, m, arm, **cfg)
            add(arm, r)
            if arm == "B":
                add("flipOnce", tr[..., 5])
                for alpha in (0.5, 1.0, 1.5):
                    add("R" + str(alpha), r, alpha)
            norms[arm] = tr[..., 7:9] if arm == "B" else tr
            norms[arm] = norms[arm][z["valid"]].square().sum(1).sqrt().mean(0).tolist()
            assert tr.isfinite().all()
    scores = torch.stack(list(logs.values()), -1)
    assert scores.isfinite().all()
    ev = events(d, z, scores.numpy(), sc)

    def reduce(x):
        return torch.stack(
            [
                x[start:h].double().reshape(h - start, 256, 4).sum((0, 2))
                for start, h in [(32, 47), (32, 33), (33, 37), (37, 47), (47, 62)]
            ]
        )

    np.savez_compressed(
        path(j),
        names=list(logs),
        gapnames=list(errors),
        n=reduce(focus).numpy(),
        mae=torch.stack([reduce(x * focus) for x in errors.values()]).numpy(),
        **ev,
    )
    path(j).with_suffix(".json").write_text(
        json.dumps(dict(norms=norms, flips=flips, echo=echo))
    )
    return j, len(ev["ids"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1]
    if mode == "old":
        import time

        for _ in range(180):
            if (D / "valid_models" / "ready").exists():
                break
            time.sleep(1)
        else:
            raise RuntimeError("missing valid supervised probes")
    if mode == "scale":
        pool(scales, range(3), 3)
    else:
        seq = jobs(CAL if mode == "old" else NEW)
        print(score(seq[0]), flush=True)
        pool(score, seq[1:], 10)
