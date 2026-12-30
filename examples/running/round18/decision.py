"""Mechanical G1 decision. No comparison below can select a model on TEST."""

import json

import numpy as np

from .model import GRID
from .offline import LOCK, NAMES
from .summary import read_table, save
from .verify import TABLE


def metric(data, arm, window="primary", h=3, scene=6, split="test", group="blocker"):
    rows = [
        r
        for r in data
        if r["arm"] in ("E0", arm)
        and r["group"] == group
        and r["split"] == split
        and r["window"] == window
        and int(r["h"]) == h
        and int(r["scene"]) == scene
        and (arm != "oracle" or r["seed"] == "0")
    ]

    def avg(a):
        x = [float(r["mae"]) for r in rows if r["arm"] == a]
        assert len(x) == (1 if arm == "oracle" else 3)
        return np.mean(x)

    return 100 * (1 - avg(arm) / avg("E0"))


def decide(stage):
    assert stage == 1
    config = json.loads(LOCK.read_text())
    selected = config["selected"]
    best = selected["best"]
    paired = read_table("paired")
    mae = read_table("offline_mae")

    def get(a, ref="E0"):
        r = next(
            x
            for x in paired
            if x["arm"] == a and x["reference"] == ref and x["scene"] == "6"
        )
        return {
            k: float(v) for k, v in r.items() if k not in ("arm", "reference", "scene")
        }

    gains = {a: get(a)["gain"] for a in NAMES}
    row = get(best)
    late = metric(mae, best, "late")
    seed_min = min(row[f"seed{i}"] for i in range(3))
    direction = get("D0", "R0")
    grid = [gains[f"M0_{x:g}"] for x in GRID]
    flat = min(abs(np.diff(grid)))
    cap = gains[selected["M4"]] - gains["R0"]
    lead = float(
        next(
            r for r in read_table("lead_ci") if r["arm"] == best and r["scene"] == "6"
        )["diff_ms"]
    )
    abc = get("C_abc", "R0")
    checks = [
        (
            "G1.1",
            "主窗改善 ≥3%，种子全正，区间下界 >0，早窗优于晚窗",
            f"{best} {row['gain']:.4f}%, min seed {seed_min:.4f}%, CI [{row['lo']:.4f}, {row['hi']:.4f}], late {late:.4f}%",
            row["gain"] >= 3 and seed_min > 0 and row["lo"] > 0 and row["gain"] > late,
        ),
        (
            "G1.2",
            "D5 不优于 E0，D0 显著差于 D1",
            f"D5/E0 {gains['D5']:.4f}%, D0/R0 CI [{direction['lo']:.4f}, {direction['hi']:.4f}], D8/R0 {get('D8', 'R0')['gain']:.4f}%",
            gains["D5"] <= 0 and direction["hi"] < 0,
        ),
        (
            "G1.3",
            "M0 相邻差 <0.5 pp，M4 落后 R0 ≤0.5 pp",
            f"min abs {flat:.4f} pp, {selected['M4']} minus R0 {cap:.4f} pp",
            flat < 0.5 and cap >= -0.5,
        ),
        (
            "G1.4",
            "相同 CAL 预算下提前量改善 ≥10 ms",
            f"{best} {lead:+.4f} ms",
            lead >= 10,
        ),
        (
            "G1.5",
            "ABC 相对 R0 改善区间下界 ≤0",
            f"C_abc/R0 {abc['gain']:.4f}%, CI [{abc['lo']:.4f}, {abc['hi']:.4f}]",
            abc["lo"] <= 0,
        ),
    ]
    result = all(c[-1] for c in checks)
    out = [
        dict(gate=k, requirement=q, value=v, status="PASS" if ok else "FAIL")
        for k, q, v, ok in checks
    ]
    out.append(
        dict(
            gate="G1",
            requirement="全部通过",
            value=best,
            status="PASS" if result else "FAIL",
        )
    )
    if not result:
        out.extend(
            dict(gate=k, requirement="前序门槛通过", value="未启动", status="NOT_RUN")
            for k in ("G2", "G3")
        )
        for name, cols in [
            ("closed_outcomes", "bank,seed,scene,arm,mode,safe,collision,timeout"),
            ("closed_cases", "bank,seed,scene,arm,mode,avoided,fixed,created"),
        ]:
            file = TABLE / (name + ".csv")
            if not file.exists():
                file.write_text(cols + "\n")
    save("gates", out)
    for r in out:
        print(*r.values())
    return result
