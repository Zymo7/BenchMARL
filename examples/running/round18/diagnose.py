"""Replay preselected failure examples without refitting any parameter."""

import json

import torch

from .model import ARMS
from .offline import LOCK, decode, frozen, read, sequence
from .summary import read_table, save
from .verify import ROOT


@torch.inference_mode()
def replay():
    best = json.loads(LOCK.read_text())["selected"]["best"]
    events = [r for r in read_table("warning_cases") if r["scene"] == "6"]
    late = sorted(events, key=lambda x: int(x["diff_ms"]))
    losses = sorted(read_table("per_map"), key=lambda x: -float(x["difference"]))
    rows = []
    for kind, entry in [
        ("largest_gap_loss", losses[0]),
        ("latest_alarm", late[0]),
        ("earliest_alarm", late[-1]),
    ]:
        bank, s, i = map(int, (entry["bank"], entry["seed"], entry["map"]))
        d = read((bank, s, 6))
        b = sequence(d, s)
        model = frozen(s, best)
        idx = slice(i * 4, i * 4 + 4)
        raw = b["raw"][:, idx].float()
        state = {}
        end = int(d["first"][i])
        for t in range(max(62, end)):
            row = raw[t]
            dist = b["dist"][t, idx]
            base = b["base"][t, idx]
            r, state, z = model.memory(
                row[:, :16],
                row,
                state,
                dist=dist,
                base=base[..., 0],
                gain=model.gain[0],
            )
            if t < 22 or (t >= 62 and t < end - 6):
                continue
            y = base + r[..., None] * model.gain
            g0, l0 = decode(base, dist)[1:]
            g, logits = decode(y, dist)[1:]
            for a in range(4):
                if not b["valid"][t, i * 4 + a]:
                    continue
                rows.append(
                    dict(
                        example=kind,
                        bank=bank,
                        seed=s,
                        map=i,
                        agent=a,
                        tick=t,
                        first=end,
                        contact_agent=int(d["who"][i, a, 2]),
                        blocker_near=int(b["small"][t, i * 4 + a]),
                        gap3_valid=int(b["mask"][t, i * 4 + a, 1]),
                        gap3=float(b["gap"][t, i * 4 + a, 1]),
                        E0_gap3=float(g0[a, 1].clamp(0, 0.5)),
                        best_gap3=float(g[a, 1].clamp(0, 0.5)),
                        E0_score=float(l0[a, 2]),
                        best_score=float(logits[a, 2]),
                        writes=int((z["g"][a] > 0).sum()),
                        W_norm=float(z["norm"][a]),
                        max_error=float(z["e"][a].abs().max()),
                        max_read=float(r[a].abs().max()),
                    )
                )
    save("case_replay", rows)
    models = []
    for a in ARMS:
        for s in range(3):
            model = frozen(s, a)
            meta = json.loads((ROOT / "runs" / f"{a}-{s}" / "done.json").read_text())
            models.append(
                dict(
                    **meta,
                    **dict(
                        zip(
                            (
                                "echo1",
                                "echo3",
                                "echo5",
                                "gap1",
                                "gap3",
                                "gap5",
                                "logit1",
                                "logit3",
                                "logit5",
                            ),
                            model.gain.tolist(),
                        )
                    ),
                )
            )
    save("gains", models)
    print(
        "Case replays",
        [
            (r["bank"], r["seed"], r["map"], r.get("diff_ms"))
            for r in (losses[0], late[0], late[-1])
        ],
    )


if __name__ == "__main__":
    replay()
