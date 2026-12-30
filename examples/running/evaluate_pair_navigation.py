"""Deterministic paired rollout of IPPO checkpoints on held-out two-agent starts."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from benchmarl.environments.vmas.pair_metrics import score_pair
from benchmarl.experiment import Experiment
from benchmarl.models.diff_han import DifferentiableHan


def prepare(env, layout, count, repeats, seed):
    s = env.scenario
    s.set_layout(layout)
    td = env.reset()
    rng = torch.Generator().manual_seed(seed)
    sign = torch.tensor([1.0, -1.0]).repeat(count // 2)
    # Pair both priorities with identical goals and decision geometry.
    noise = torch.rand(count // 2, 2, 2, generator=rng).repeat_interleave(2, 0) * 2 - 1
    depth = dict(open=1.12, gate=1.12, blocked=0.14, history=0.38)[layout]
    starts = torch.zeros(count, 2, 2)
    starts[:, :, 0] = torch.tensor([-depth, depth])
    if layout == "history":
        starts[:, :, 0] -= sign[:, None] * torch.tensor([0.06, 0.04])
    else:
        starts[:, :, 0] += sign[:, None] * 0.02
        starts += noise * (0.012 if layout == "blocked" else 0.08)
    goals = torch.tensor([[1.30, 0.0], [-1.30, 0.0]]) + 0.075 * (
        torch.rand(count // 2, 2, 2, generator=rng).repeat_interleave(2, 0) * 2 - 1
    )
    s.motion_sign.copy_(sign.repeat(repeats))
    for i, a in enumerate(s.world.agents):
        a.set_pos(starts[:, i].repeat(repeats, 1), None)
        s.goals[i].set_pos(goals[:, i].repeat(repeats, 1), None)
    s.goal_distance.copy_((starts - goals).norm(dim=-1).repeat(repeats, 1))
    td["agents", "observation"] = torch.stack(
        [s.observation(a) for a in s.world.agents], 1
    )
    return td, starts, goals


@torch.no_grad()
def evaluate(
    exp, name, layout, count, seed, encounter=False, retentions=None, interventions=True
):
    policy = exp.group_policies["agents"]
    net = next((m for m in policy.modules() if isinstance(m, DifferentiableHan)), None)
    labels = [name]
    if retentions is not None:
        if (
            encounter
            or net is None
            or net.base_mode != "interaction"
            or not all(0 <= x <= 1 for x in retentions)
        ):
            raise ValueError(
                "Retention sweep requires interaction HAN, no other interventions and coefficients in [0,1]"
            )
        labels = ["han" if x == 1 else f"lambda_{x}" for x in retentions]
        retention = (
            torch.tensor(retentions)
            .repeat_interleave(count)[:, None, None]
            .expand(-1, 2, 1)
        )
    elif net is not None and interventions:
        labels += ["freeze0", "freeze4", "clear4"]
        if encounter:
            labels += ["freeze_peer", "clear_peer"]
    env = exp.test_env
    s = env.scenario
    td, starts, goals = prepare(env, layout, count, len(labels), seed)
    trace = []
    # Use the unmodified HAN trajectory to time both interventions. Wait for
    # a full four observations from the first detection and a committed write.
    trigger = torch.full((count,), 201, dtype=torch.long)
    for t in range(200):
        if retentions is not None:
            td["agents", "han_retention"] = retention
        elif net is not None and interventions:
            freeze = torch.zeros(len(labels) * count, 2, 1, dtype=torch.bool)
            freeze[count : 2 * count] = True
            freeze[2 * count : 3 * count] = t >= 4
            if encounter:
                visible = (
                    td["agents", "observation"][:count, :, 20:].gt(0).any(dim=(1, 2))
                )
                trigger[visible & (trigger == 201)] = ((t + 7) // 4) * 4
                freeze[4 * count : 5 * count] = (t >= trigger)[:, None, None]
                if (trigger == t).any():
                    for key in net.keys_by_name.values():
                        td[key][5 * count :][trigger == t] = 0
            td["agents", "han_freeze"] = freeze
            if t == 4:
                for key in net.keys_by_name.values():
                    td[key][3 * count : 4 * count] = 0
        td["agents", "action"] = policy.get_dist(td).deterministic_sample
        step = env.step(td)
        trace.append(
            (
                torch.stack([a.state.pos for a in s.world.agents], 1),
                s.goal_reached.clone(),
                s.peer_contact.clone(),
                s.obstacle_contact.clone(),
            )
        )
        td = env.step_mdp(step)
    positions, arrived, peer, wall = [torch.stack(v) for v in zip(*trace)]
    result = {}
    for j, label in enumerate(labels):
        rows = []
        for i in range(count):
            k = j * count + i
            done = arrived[:, k].all(-1)
            n = int(done.nonzero()[0].item()) + 1 if done.any() else 200
            priority = i % 2 if layout == "history" else None
            metrics = score_pair(
                positions[:n, k], arrived[:n, k], peer[:n, k], wall[:n, k], priority
            )
            rows.append(
                dict(
                    map=i,
                    intervention_step=int(trigger[i])
                    if label in ("freeze_peer", "clear_peer") and trigger[i] < n
                    else None,
                    priority=priority,
                    goals=goals[i].tolist(),
                    metrics=metrics,
                    positions=[starts[i].tolist()] + positions[:n, k].tolist(),
                    contacts=(peer[:n, k] | wall[:n, k]).tolist(),
                )
            )
        result[label] = rows
    return result


def summarize(results):
    summary = {}
    for label, rows in results.items():
        metrics = [row["metrics"] for row in rows]
        counts = {
            key: sum(bool(m[key]) for m in metrics)
            for key in (
                "safe",
                "arrived",
                "peer_collision",
                "obstacle_collision",
                "deadlock",
                "recovered",
                "timeout",
            )
        }
        if metrics[0]["correct_order"] is not None:
            counts["correct_order"] = sum(m["correct_order"] for m in metrics)
            counts["safe_correct"] = sum(
                m["correct_order"] and m["safe"] for m in metrics
            )
        if "han" in results and label != "han":
            for winner, loser in [("han", label), (label, "han")]:
                counts[winner + "_only_safe"] = [
                    a["map"]
                    for a, b in zip(results[winner], results[loser])
                    if a["metrics"]["safe"] and not b["metrics"]["safe"]
                ]
        summary[label] = counts
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--layout", choices=["gate", "open", "history", "blocked"], required=True
    )
    p.add_argument("--frames", type=int, default=196608)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=8123)
    p.add_argument("--models", nargs="+", default=["mlp", "gru", "han"])
    p.add_argument(
        "--encounter",
        action="store_true",
        help="Also freeze or clear after the first peer detection and write",
    )
    args = p.parse_args()
    if args.count < 2 or args.count % 2:
        p.error("count must be positive and even")
    results = {}
    checkpoints = {}
    for name in args.models:
        matches = list(
            (args.root / name).glob(f"*/checkpoints/checkpoint_{args.frames}.pt")
        )
        if len(matches) != 1:
            raise ValueError(f"Expected one checkpoint for {name}, found {matches}")
        checkpoints[name] = str(matches[0])
        with tempfile.TemporaryDirectory() as tmp:
            exp = Experiment.reload_from_file(
                str(matches[0]),
                {
                    "save_folder": tmp,
                    "evaluation_episodes": args.count
                    * ((6 if args.encounter else 4) if name == "han" else 1),
                },
            )
            try:
                results.update(
                    evaluate(
                        exp, name, args.layout, args.count, args.seed, args.encounter
                    )
                )
            finally:
                exp.close()
    summary = summarize(results)
    suffix = "_encounter" if args.encounter else ""
    out = (
        args.root
        / f"eval_{args.layout}_{args.frames}_{args.seed}_{args.count}_{'_'.join(args.models)}{suffix}.json"
    )
    out.write_text(
        json.dumps(
            dict(
                layout=args.layout,
                seed=args.seed,
                count=args.count,
                checkpoints=checkpoints,
                summary=summary,
                results=results,
            )
        )
    )
    print(summary)
