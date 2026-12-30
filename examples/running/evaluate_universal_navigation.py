"""Deterministic, paired navigation rollouts. All probabilities are fractions."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas._universal_navigation import EVENTS, LIMITED_EVENTS
from benchmarl.environments.vmas.general_navigation import LAYOUTS
from benchmarl.models.navigation import NavigationConfig, NavigationHan
from examples.running.navigation_orca import orca

SPLITS = {"validation": 110031, "test": 821349, "unseen": 943281}
MODES = ("normal", "freeze", "clear", "retention", "write")


def load_actor(run, agents):
    if str(run) == "orca":
        return None, dict(
            model=dict(kind="orca", history=1, rays=64), seed=-1, parameters=0, frames=0
        )
    meta = json.loads((run / "settings.json").read_text())
    actor = NavigationConfig(**meta["model"]).actor(agents)
    actor.load_state_dict(
        torch.load(run / "actor.pt", map_location="cpu", weights_only=True)
    )
    return actor.eval(), meta


def act(net, obs, state, t, onset, mode):
    reset = torch.full((*obs.shape[:-1], 1), t == 0, dtype=torch.bool)
    kwargs = {}
    if t >= onset:
        if mode == "freeze":
            kwargs["freeze"] = True
        if mode == "clear" and t == onset:
            state["weight0"] = torch.zeros_like(state["weight0"])
        if mode == "retention":
            kwargs["retention"] = obs.new_full((*obs.shape[:-1], 1), 0.9)
        if mode == "write":
            kwargs["write"] = 1.0
    logits, state = net.step(obs, state, reset, **kwargs)
    return logits[..., :2].tanh(), state


def summary(data, mask):
    safe = data["complete"] & ~data["collision"]

    def mean(v, m=mask):
        return float(v[m].double().mean()) if m.any() else None

    return dict(
        n=int(mask.sum()),
        **{k: mean(v) for k, v in data.items() if k not in ("steps", "path")},
        safe=mean(safe),
        timeout=mean(~data["complete"] & ~data["collision"]),
        steps=mean(data["steps"], mask & safe),
        path=mean(data["path"], mask & safe),
    )


def recovery(trace, control, onset):
    """Paired 5-step net progress. Report censoring instead of treating failures as recovered."""
    current = trace[:, onset:].unfold(1, 5, 1).sum(-1)
    target = control[:, onset:].unfold(1, 5, 1).sum(-1)
    loss = target - current
    affected = loss[:, 0] > 0.01
    # Require a useful, positive rate even when the control has already stopped.
    ok = (loss <= 0.01) & (current > 0.01)
    recovered = affected & ok.any(1)
    delay = ok.long().argmax(1) + 5
    return dict(
        initial_gap=loss[:, 0].mean().item(),
        affected=int(affected.sum()),
        recovered=int(recovered.sum()),
        censored=int((affected & ~recovered).sum()),
        recovery_steps=float(delay[recovered].float().mean())
        if recovered.any()
        else None,
        late_gap=loss[:, -1].mean().item(),
    )


@torch.inference_mode()
def rollout(actor, meta, args, event, mode, observer=None):
    n = args.agents
    layouts = ("swarm",) if args.swarm else LAYOUTS
    count = args.per_layout * len(layouts)
    task = VmasTask.GENERAL_NAVIGATION.get_from_yaml()
    task.config.update(
        universal=True,
        n_agents=n,
        history=meta["model"]["history"],
        rays=meta["model"]["rays"],
        layout="swarm" if args.swarm else "mixed",
        heldout=args.split == "unseen",
        fixed_density=args.fixed_density,
        disturbance=event,
        event_step=args.onset,
        duration=args.duration,
    )
    seed = SPLITS[args.split]
    env = task.get_env_fun(count, True, seed, "cpu")()
    try:
        s = env.scenario
        if not args.swarm:
            s.set_evaluation_layouts()
        env.set_seed(seed)
        torch.manual_seed(seed)
        td = env.reset()

        def positions(entities):
            return torch.stack([a.state.pos for a in entities], 1)

        previous = positions(s.world.agents)
        goals = positions(s.goals)
        obstacles = positions(s.obstacles)
        if observer is not None:
            observer.start(s, previous, goals, obstacles)
        digest = hashlib.sha256()
        for tensor in (
            previous,
            goals,
            obstacles,
            s.phase_offset,
            s.speed,
            s.mask_start,
            s.mask_length,
            s.rotation,
            s.wind,
        ):
            digest.update(tensor.contiguous().numpy().tobytes())
        state = (
            {}
            if actor is None
            else {k: torch.zeros(count, n, *v) for k, v in actor.shapes.items()}
        )
        live = torch.ones(count, dtype=torch.bool)
        hits = torch.zeros(count, n, 3, dtype=torch.bool)
        arrived = torch.zeros(count, n, dtype=torch.bool)
        min_gap = torch.full((count,), torch.inf)
        steps = torch.zeros(count, dtype=torch.long)
        path = torch.zeros(count, n)
        span_ok = live.clone()
        progress = torch.zeros(count, args.horizon)
        prior = s.goal_distance.clone()
        times = []
        for t in range(args.horizon):
            start = time.perf_counter_ns()
            if actor is None:
                action = orca(s)
            else:
                action, state = act(
                    actor, td["agents", "observation"], state, t, args.onset, mode
                )
            times.append((time.perf_counter_ns() - start) / 1e6)
            if not action.isfinite().all():
                raise ValueError("Nonfinite action")
            td["agents", "action"] = action
            step = env.step(td)
            pos = positions(s.world.agents)
            d = torch.cdist(pos, pos)
            peer = d.masked_fill(s.self_mask, torch.inf).amin(-1)
            gap = torch.stack(
                (
                    peer - 2 * s.agent_radius,
                    torch.cdist(pos, obstacles).amin(-1)
                    - s.agent_radius
                    - s.obstacle_radius,
                    (pos - s.blocker.state.pos[:, None]).norm(dim=-1)
                    - s.agent_radius
                    - s.blocker.shape.radius,
                ),
                -1,
            )
            min_gap = torch.minimum(
                min_gap, gap.amin((1, 2)).masked_fill(~live, torch.inf)
            )
            hits |= (gap <= s.contact_tolerance) & live[:, None, None]
            span_ok &= ~live | ((peer.amin(1) >= 0.22) & (d.amax((1, 2)) <= 1.25))
            path += (pos - previous).norm(dim=-1) * live[:, None]
            progress[:, t] = (prior - s.goal_distance).mean(1) * live
            if observer is not None:
                # Inspect the realized transition only after committing the action.
                observer.transition(t, s, live, pos, gap, action)
            prior = s.goal_distance.clone()
            previous = pos
            steps += live
            arrived |= s.goal_reached & live[:, None]
            live &= ~step["next", "done"].squeeze(-1)
            if not live.any():
                break
            td = env.step_mdp(step)
        complete = arrived.all(1)
        collision = hits.any((1, 2))
        data = dict(
            complete=complete,
            collision=collision,
            arrival=arrived.float().mean(1),
            individual_safe=(arrived & ~hits.any(-1)).float().mean(1),
            peer=hits[:, :, 0].any(1),
            static=hits[:, :, 1].any(1),
            dynamic=hits[:, :, 2].any(1),
            min_gap=min_gap,
            steps=steps,
            path=path.mean(1),
        )
        if args.swarm:
            data["strict"] = complete & ~collision & span_ok
        latency = torch.tensor(times[5:]).quantile(torch.tensor([0.5, 0.95])).tolist()
        rows = []
        for i, name in enumerate((*layouts, "all")):
            mask = (
                torch.ones(count, dtype=torch.bool)
                if name == "all"
                else torch.arange(count) // args.per_layout == i
            )
            rows.append(
                dict(
                    layout=name,
                    **summary(data, mask),
                    event=event,
                    mode=mode,
                    map_hash=digest.hexdigest(),
                    batch_p50_ms=latency[0],
                    batch_p95_ms=latency[1],
                )
            )
        return rows, progress, data
    finally:
        env.close()


def evaluate(args):
    actor, meta = load_actor(args.run, args.agents)
    if any(m != "normal" for m in args.modes) and not isinstance(actor, NavigationHan):
        raise ValueError("Memory interventions require a HAN")
    if "write" in args.modes and meta["model"]["kind"] != "adaptive":
        raise ValueError("Only adaptive HAN has a write gate")
    if args.swarm and args.agents != 4:
        raise ValueError("Swarm4 requires four agents")
    if (
        args.per_layout < 1
        or not 1 <= args.onset <= args.horizon - 5
        or not 6 <= args.horizon <= 200
    ):
        raise ValueError("Invalid evaluation batch, onset or horizon")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(
        json.dumps(dict(config=vars(args), training=meta), default=str, indent=2)
    )
    with (args.output / "summary.csv").open("x") as stream:
        for event in dict.fromkeys(["normal", *args.events]):
            for mode in dict.fromkeys(["normal", *args.modes]):
                rows, trace, data = rollout(actor, meta, args, event, mode)
                if event == "normal" and mode == "normal":
                    control = trace
                    digest = rows[0]["map_hash"]
                if digest != rows[0]["map_hash"]:
                    raise RuntimeError("Mismatched evaluation maps")
                for i, row in enumerate(rows):
                    sl = (
                        slice(None)
                        if row["layout"] == "all"
                        else slice(i * args.per_layout, (i + 1) * args.per_layout)
                    )
                    row.update(recovery(trace[sl], control[sl], args.onset))
                    if not stream.tell():
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                torch.save(
                    dict(progress=trace, **data), args.output / f"{event}-{mode}.pt"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run",
        type=Path,
        help="Training output directory, or orca for the geometric reference",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--agents", type=int, choices=(4, 8, 16, 32), default=4)
    p.add_argument("--per-layout", type=int, default=32)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--split", choices=SPLITS, default="validation")
    p.add_argument("--events", choices=(*EVENTS, *LIMITED_EVENTS), nargs="+", default=["normal"])
    p.add_argument("--modes", choices=MODES, nargs="+", default=["normal"])
    p.add_argument("--fixed-density", action="store_true")
    p.add_argument("--swarm", action="store_true")
    p.add_argument("--onset", type=int, default=24)
    p.add_argument("--duration", type=int, default=12)
    evaluate(p.parse_args())
