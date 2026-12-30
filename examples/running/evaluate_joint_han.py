"""Compare jointly trained R4 HAN checkpoints on validation and paired tests."""

import argparse
import json
from pathlib import Path
import tempfile
from benchmarl.experiment import Experiment
from benchmarl.models.diff_han import DifferentiableHan
from examples.running.evaluate_pair_navigation import evaluate, summarize
from examples.running.report_pair_navigation import cue_response, write_csv

BUDGETS = (196608, 327680, 458752, 501760)
RATES = ("1.00", "0.95", "0.90")
TESTS = ((8123, 32), (9271, 128))


def assess(root, rate, task, frames, seed, count):
    base = root / rate
    if frames == 196608:
        base = base / "start"
    (checkpoint,) = (base / task / "han").glob(f"*/checkpoints/checkpoint_{frames}.pt")
    layouts = ["gate", "blocked"] if task == "gate" else ["history"]
    with tempfile.TemporaryDirectory() as tmp:
        exp = Experiment.reload_from_file(
            str(checkpoint), {"save_folder": tmp, "evaluation_episodes": count}
        )
        try:
            net = next(
                m
                for m in exp.group_policies["agents"].modules()
                if isinstance(m, DifferentiableHan)
            )
            if (
                (net.retention_gate is not None) != (rate == "adaptive")
                or (rate != "adaptive" and net.retention != float(rate))
                or exp.total_frames != frames
                or exp.test_env.scenario.pair_reward != "r4"
            ):
                raise ValueError("Checkpoint does not match requested R4 run")
            for layout in layouts:
                commits = []
                handle = None
                if net.retention_gate is not None:
                    handle = net.retention_gate.register_forward_hook(
                        lambda module, inputs, output: commits.append(
                            (0.8 + 0.2 * output.sigmoid()).squeeze(-1)
                        )
                    )
                try:
                    rows = evaluate(
                        exp, "han", layout, count, seed, interventions=False
                    )["han"]
                finally:
                    if handle is not None:
                        handle.remove()
                if commits:
                    for i, row in enumerate(rows):
                        row["retention"] = [
                            gate[i].tolist()
                            for gate in commits[: row["metrics"]["steps"] // 4]
                        ]
                    if seed != 6141:
                        validation = read(root, rate, layout, frames, 6141)["rows"]
                        values = [
                            v
                            for r in validation
                            for pair in r["retention"]
                            for v in pair
                        ]
                        fixed = sum(values) / len(values)
                        for label, value in [("mean", fixed), ("initial", 0.90)]:
                            control = evaluate(
                                exp, "han", layout, count, seed, retentions=[value]
                            )
                            for row, ref in zip(rows, next(iter(control.values()))):
                                row[label + "_retention"] = value
                                row[label + "_metrics"] = ref["metrics"]
                path = root / rate / f"{layout}_{frames}_{seed}.json"
                path.write_text(json.dumps(dict(checkpoint=str(checkpoint), rows=rows)))
                print(path, summarize({"han": rows})["han"])
        finally:
            exp.close()


def read(root, rate, layout, frames, seed):
    return json.loads((root / rate / f"{layout}_{frames}_{seed}.json").read_text())


def select(root, rate, task):
    def score(frames):
        if task == "history":
            return sum(
                r["metrics"]["safe"] and r["metrics"]["correct_order"]
                for r in read(root, rate, task, frames, 6141)["rows"]
            )
        return sum(
            r["metrics"]["safe"]
            for layout in ("gate", "blocked")
            for r in read(root, rate, layout, frames, 6141)["rows"]
        )

    return max(BUDGETS, key=score)


def report(root, rates=RATES):
    totals = []
    paired = []
    for layout in ["gate", "blocked", "history"]:
        for mode in [*BUDGETS, "final", "selected"]:
            task = "gate" if layout == "blocked" else layout
            seeds = TESTS if isinstance(mode, str) else [(6141, 32)]
            groups = {}
            for rate in rates:
                frames = (
                    select(root, rate, task)
                    if mode == "selected"
                    else (501760 if mode == "final" else mode)
                )
                rows = [
                    r
                    for seed, _ in seeds
                    for r in read(root, rate, layout, frames, seed)["rows"]
                ]
                groups[rate] = rows
                counts = summarize({"han": rows})["han"]
                changed, correct, both = cue_response(rows)
                metrics = [r["metrics"] for r in rows]
                totals.append(
                    dict(
                        layout=layout,
                        split=mode if isinstance(mode, str) else "validation",
                        retention=rate,
                        frames=frames,
                        n=len(rows),
                        **{
                            k: counts.get(k)
                            for k in [
                                "safe",
                                "arrived",
                                "timeout",
                                "peer_collision",
                                "obstacle_collision",
                                "deadlock",
                                "recovered",
                                "correct_order",
                                "safe_correct",
                            ]
                        },
                        left_first=sum(
                            a is not None and (b is None or a < b)
                            for a, b in (m["crossing_steps"] for m in metrics)
                        ),
                        pairs_switched=changed,
                        pairs_correct=correct,
                        pairs_safe_correct=both,
                    )
                )
            if isinstance(mode, str):
                for i, ref in enumerate(groups[rates[0]]):
                    row = dict(
                        layout=layout,
                        split=mode,
                        seed=8123 if i < 32 else 9271,
                        map=ref["map"],
                        priority=ref["priority"],
                    )
                    for rate, rows in groups.items():
                        r = rows[i]
                        if (r["goals"], r["positions"][0]) != (
                            ref["goals"],
                            ref["positions"][0],
                        ):
                            raise ValueError("Unmatched initial states")
                        row.update({f"{rate}_{k}": v for k, v in r["metrics"].items()})
                    paired.append(row)
    write_csv(root / "summary.csv", totals)
    write_csv(root / "paired.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--rate", choices=(*RATES, "adaptive"))
    p.add_argument("--task", choices=["history", "gate"])
    p.add_argument("--frames", type=int, choices=BUDGETS)
    p.add_argument(
        "--adaptive", action="store_true", help="Report adaptive vs matched fixed 0.90"
    )
    args = p.parse_args()
    if args.frames:
        assess(args.root, args.rate, args.task, args.frames, 6141, 32)
        if args.frames == 501760:
            for frames in sorted({501760, select(args.root, args.rate, args.task)}):
                for seed, count in TESTS:
                    assess(args.root, args.rate, args.task, frames, seed, count)
    else:
        report(args.root, ("0.90", "adaptive") if args.adaptive else RATES)
