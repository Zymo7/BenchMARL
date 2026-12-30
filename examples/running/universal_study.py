"""Generate or execute one stage at a time. Completed runs are reused only on exact match."""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

from benchmarl.environments.vmas._universal_navigation import EVENTS
from benchmarl.models.navigation import HAN_MODELS, MODELS, NavigationConfig

STAGES = ("perception", "safety", "adaptation", "scale", "capacity", "references")


def variants(stage):
    if stage == "perception":
        for kind, rays, encoder in itertools.product(
            ("H0", "gru", "F3"), (16, 32, 64, 128), ("linear", "cnn")
        ):
            yield NavigationConfig(kind, rays, 1, 16, encoder), {}
        for kind, history in itertools.product(("H0", "gru", "F3"), (3, 5)):
            yield NavigationConfig(kind, 64, history), {}
    elif stage == "safety":
        for kind in ("H0", "adaptive"):
            for changes in (
                {},
                {"risk_cost": 0.04},
                {"budget": 0.05},
                {"hard_fraction": 0.4},
                {"algorithm": "mappo"},
            ):
                yield NavigationConfig(kind), changes
    elif stage in ("adaptation", "scale"):
        for kind in ("H0", "gru", *HAN_MODELS):
            for perturb in (False, True):
                changes = dict(perturb=perturb, risk_cost=0.04)
                if stage == "scale":
                    changes.update(agents=8, mix_counts=True)
                yield NavigationConfig(kind), changes
    elif stage == "capacity":
        for kind, width in itertools.product(MODELS, (8, 16, 32, 64, 128)):
            yield (
                NavigationConfig(kind, 64, 5, width),
                dict(perturb=True, risk_cost=0.04),
            )
    elif stage == "references":
        for kind in ("long", "lstp", "adaptive", "gru", "H0"):
            for history in (3, 5):
                yield (
                    NavigationConfig(
                        kind, 128, history, 256 if kind in ("long", "lstp") else 32
                    ),
                    dict(perturb=True, risk_cost=0.04),
                )


def size_matched(kind, rays, history, encoder, target):
    """Enumerate even widths and match the full deployed actor, not just the core."""
    step = 4 if kind == "lstp" else 2

    def count(width):
        actor = NavigationConfig(kind, rays, history, width, encoder).actor()
        return sum(p.numel() for p in actor.parameters())

    lo, hi = 4, 256
    while hi - lo > step:
        mid = ((lo + hi) // (2 * step)) * step
        if count(mid) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda width: abs(count(width) - target))


def commands(args):
    for model, changes in variants(args.stage):
        if args.kinds and model.kind not in args.kinds:
            continue
        if args.match:
            model.width = size_matched(
                model.kind, model.rays, model.history, model.encoder, args.match
            )
        for seed in range(args.seeds):
            name = f"{model.kind}-{model.rays}x{model.history}-{model.encoder}-{model.width}"
            suffix = "-".join(f"{k}_{v}" for k, v in changes.items() if v)
            run = args.root / args.stage / f"{name}-{suffix or 'base'}" / str(seed)
            cmd = [
                sys.executable,
                "-m",
                "examples.running.train_universal_navigation",
                model.kind,
                "--output",
                str(run),
                "--frames",
                str(args.frames),
                "--seed",
                str(seed),
                "--width",
                str(model.width),
                "--rays",
                str(model.rays),
                "--history",
                str(model.history),
            ]
            if model.encoder != "paper":
                cmd += ["--encoder", model.encoder]
            for k, v in changes.items():
                if v is False:
                    continue
                cmd.append("--" + k.replace("_", "-"))
                if v is not True:
                    cmd.append(str(v))
            yield run, "actor.pt", cmd
            scenarios = [(4, False)]
            if args.stage == "scale":
                scenarios.extend(itertools.product((8, 16, 32), (False, True)))
            for n, density in scenarios:
                out = run / f"{args.split}-{n}-{'density' if density else 'area'}"
                evaluation = [
                    sys.executable,
                    "-m",
                    "examples.running.evaluate_universal_navigation",
                    str(run),
                    "--output",
                    str(out),
                    "--split",
                    args.split,
                    "--per-layout",
                    str(args.per_layout),
                    "--agents",
                    str(n),
                ]
                if density:
                    evaluation.append("--fixed-density")
                if args.stage == "adaptation":
                    evaluation += ["--events", *EVENTS]
                    if model.kind in HAN_MODELS:
                        evaluation += ["--modes", "freeze", "clear"]
                        if model.kind != "fixed":
                            evaluation.append("retention")
                        if model.kind == "adaptive":
                            evaluation.append("write")
                yield out, "summary.csv", evaluation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--frames", type=int, default=3002368)
    p.add_argument("--per-layout", type=int, default=32)
    p.add_argument(
        "--split", choices=("validation", "test", "unseen"), default="validation"
    )
    p.add_argument("--kinds", nargs="+", choices=MODELS)
    p.add_argument(
        "--match", type=int, help="Target total parameters for perception or adaptation"
    )
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.match is not None and (
        args.stage not in ("perception", "adaptation") or args.match <= 0
    ):
        p.error("Matching requires perception/adaptation and a positive target")
    if min(args.seeds, args.per_layout, args.frames) <= 0 or args.frames % 4096:
        p.error("Use positive counts and whole training batches")
    for path, product, cmd in commands(args):
        print(json.dumps(cmd, ensure_ascii=False), flush=True)
        if not args.execute:
            continue
        done = path / "completed.json"
        if (
            done.exists()
            and json.loads(done.read_text()) == cmd
            and (path / product).exists()
        ):
            continue
        if path.exists():
            raise FileExistsError(f"Different or unfinished trial at {path}")
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        done.write_text(json.dumps(cmd, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
