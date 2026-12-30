"""Native VMAS paired rollouts with substep collision scoring.

The previous endpoint archive is read-only. Results go under REVIEW, alongside
a simultaneous endpoint observation for exact round 14 reproduction checks.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from benchmarl.models.avoidance import Avoidance, risk_gate
from examples.running.evaluate_universal_navigation import load_actor
from .collision import CollisionRecorder, positions as pos
from .world import scenario, geometry, maps, ROOT, SPLITS, BRANCHES, REWARDS, predict

CONTINUOUS = ROOT / "连续运动复评"
REVIEW = ROOT / "子步碰撞复评"
OLD = ROOT.parent / "13_自适应赫布更新"
LEGACY = ROOT.parent / "12_时序雷达与三步风险奖励"
SETS = ("test", "confirm", "unseen")
REF = ("P3old", "D", "F")
EXTRA = ("off24", "freeze24", "clear24", "offRisk", "clearRisk", "shuffleRisk")
STAT = (
    "g",
    "write",
    "forget",
    "read",
    "retention",
    "norm",
    "logit_delta",
    "act_delta",
    "brake",
    "side",
    "pred_gain",
    "pred_before",
    "pred_after",
    "memory_change",
    "novelty",
    "risk_cost",
    "near_cost",
    "progress",
    "reward",
)
WINDOWS = ("active", "low", "high", "first_risk", "pre_collision", "safe_near")


def weights(group, seed):
    if group == "P3old":
        return OLD / "runs" / f"P3-{seed}" / "actor.pt"
    if group in ("D", "F"):
        return LEGACY / "runs" / f"{group}-{seed}" / "actor.pt"
    if group == "prefix":
        decision = ROOT / "selection.json"
        if not decision.exists():
            return None
        selected = json.loads(decision.read_text())["selected"]
        return ROOT / "runs" / f"{selected}-{seed}" / "prefix.pt"
    return ROOT / "runs" / f"{group}-{seed}" / "actor.pt"


def archive_target(group, seed, split, mode):
    """Original endpoint-only archive (legacy readers and paired checks)."""
    return ROOT / "eval" / f"{group}-{seed}" / f"{split}_{mode}.pt"


def target(group, seed, split, mode, continuous=False):
    return (
        (CONTINUOUS if continuous else REVIEW)
        / "eval"
        / f"{group}-{seed}"
        / f"{split}_{mode}.pt"
    )


def load(group, seed):
    path = weights(group, seed)
    if group in REF:
        actor, meta = load_actor(path.parent, 4)
        return actor, meta["model"]["history"], "R00"
    data = torch.load(path, map_location="cpu", weights_only=True)
    actor = Avoidance(group if group in BRANCHES else "P3")
    actor.load_state_dict(data["actor"] if group == "prefix" else data)
    reward = (
        data["reward"]
        if group == "prefix"
        else json.loads((path.parent / "settings.json").read_text())["reward"]
    )
    return actor.eval(), 3, reward


def controls(mode, t, trigger, first):
    zeros = torch.zeros_like(trigger)
    always = ~zeros
    off = {
        "off": always,
        "off24": always if t >= 24 else zeros,
        "offRisk": trigger,
    }.get(mode, zeros)
    clear = {"clear24": always if t == 24 else zeros, "clearRisk": first}.get(
        mode, zeros
    )
    return {
        k: x[:, None, None]
        for k, x in dict(
            off=off,
            clear=clear,
            freeze=always if mode == "freeze24" and t >= 24 else zeros,
            shuffle=first if mode == "shuffleRisk" else zeros,
        ).items()
    }


def measure(s, trace, action, obs, active, radius, reward):
    # True geometry is only used here, after computing the policy action.
    p = pos(s.world.agents)
    v = obs[..., :2]
    objects = pos([*s.obstacles[:4], s.blocker])
    base = trace["base"].tanh()
    diff = action - base
    axis = v / v.norm(dim=-1, keepdim=True).clamp_min(0.001)
    brake = -(axis * diff).sum(-1)
    side = (axis[..., 0] * diff[..., 1] - axis[..., 1] * diff[..., 0]).abs()
    predictions = []
    for u in (base, action):
        _, gap = predict(
            p, v, u * active[..., None], objects, s.blocker_velocity, radius, 5, 0.03
        )
        predictions.append(gap)
    risk, _ = predict(
        p,
        v,
        action * active[..., None],
        objects,
        s.blocker_velocity,
        radius,
        *REWARDS[reward],
    )

    def metric(key):
        return trace[key].mean(-1) if key in trace else torch.zeros_like(side)

    return [
        metric("g"),
        metric("etaE"),
        metric("fE"),
        metric("rE"),
        metric("effectiveE"),
        metric("normE"),
        trace.get("correction", torch.zeros_like(action)).norm(dim=-1),
        diff.norm(dim=-1),
        brake,
        side,
        predictions[1] - predictions[0],
        *predictions,
        metric("changeE"),
        metric("nE"),
        0.02 * risk,
    ]


def reduce_trace(buffer, first_hit, safe):
    vals, enabled, near, culprit, event = map(torch.stack, zip(*buffer))
    time_ids = torch.arange(len(buffer))[:, None] + 1
    hit = culprit.any(0)
    high = vals[..., 0] >= 0.5
    lead = first_hit - time_ids
    masks = [
        enabled,
        enabled & ~high,
        enabled & high,
        enabled & event,
        enabled & (lead >= 0)[..., None] & (lead < 5)[..., None] & hit[None],
        enabled & near & safe[None, :, None],
    ]
    assert vals.shape[-1] == len(STAT)
    result = {}
    assert torch.isfinite(vals).all()
    for name, mask in zip(WINDOWS, masks):
        result[name] = torch.cat(
            (mask.sum((0, 2))[:, None], (vals * mask[..., None]).sum((0, 2))), -1
        )
    return result


@torch.inference_mode()
def evaluate(job, continuous=False):
    group, seed, split, mode = job
    started = time.time()
    dest = target(*job, continuous)
    actor, history, reward = load(group, seed)
    data = maps(split, "cpu")
    n = len(data)
    s = scenario(n, split == "unseen")
    s.set_evaluation_layouts(("static", "moving"))
    torch.manual_seed(SPLITS[split])
    s.env_reset_world_at(None)
    assert torch.equal(geometry(s), data)
    s.three_step_cost = 0.0
    state = {k: torch.zeros(n, 4, *shape) for k, shape in actor.shapes.items()}
    live = torch.ones(n, dtype=torch.bool)
    reached = torch.zeros_like(live)
    contacts = CollisionRecorder(s, continuous)
    duration = torch.zeros(n, dtype=torch.long)
    trigger = torch.zeros_like(live)
    onset = torch.full_like(duration, -1)
    total_path = torch.zeros(n)
    record = mode == "on" and split == "test" and group not in REF
    buffer = []
    radius = (
        torch.tensor([0.2] * 4 + [0.25] * 4 + [0.19])
        .expand(4, 9)
        .masked_fill(torch.eye(4, 9, dtype=torch.bool), -torch.inf)
    )
    first_cmd = torch.zeros(n, 4, 2)
    for t in range(200):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        init = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        active = live[:, None] & ~s.goal_reached
        prior = pos(s.world.agents)
        trace = {}
        if group in REF:
            if history == 1:
                obs = torch.cat((obs[..., :6], obs[..., -32:]), -1)
            out, state = actor.step(obs, state, init)
        else:
            g = risk_gate(obs, state["history"][..., -1:]).squeeze(-1)
            high = (g >= 0.5) & active
            new = high.any(1) & ~trigger
            trigger |= new
            onset[new] = t
            ctl = None if mode == "on" else controls(mode, t, trigger, new)
            out, state = actor.step(obs, state, init, trace, ctl)
            if mode == "off":
                assert torch.equal(out[..., :2], trace["base"])
        action = out[..., :2].tanh()
        if group not in REF:
            first_cmd[new] = action[new]
        if record:
            details = measure(s, trace, action, obs, active, radius, reward)
        for i, a in enumerate(s.world.agents):
            a.action.u = action[:, i].clone()
            s.env_process_action(a)
        minagent, first_agent = contacts.advance(live, t + 1)
        p = pos(s.world.agents)
        total_path += ((p - prior).norm(dim=-1) * live[:, None]).mean(1)
        duration += live.long()
        if record:
            near = (1 - minagent / 0.15).clamp(0, 1)
            progress = obs[..., 2:4].norm(dim=-1) - s.goal_distance
            reward_step = s.step_reward - details[-1] * active
            values = torch.stack([*details, 0.015 * near, progress, reward_step], -1)
            buffer.append(
                (
                    values,
                    active,
                    minagent < 0.15,
                    first_agent,
                    new[:, None] & high,
                )
            )
        reached |= s.done() & live
        live &= ~reached
        if not live.any():
            break
    metrics = contacts.result(reached)
    outcome = metrics["outcome"]
    result = dict(
        group=group,
        seed=seed,
        split=split,
        mode=mode,
        **metrics,
        time=duration,
        path=total_path,
        complete=reached,
        onset=onset,
        first_cmd=first_cmd,
        weights=hashlib.sha256(weights(group, seed).read_bytes()).hexdigest(),
        map_hash=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        reward=reward,
    )
    if record:
        result["diagnostics"] = reduce_trace(
            buffer, metrics["first_time"], outcome == 0
        )
    archived = archive_target(*job)
    if continuous:
        result["motion"] = "continuous"
        baseline = torch.load(target(*job), weights_only=True, map_location="cpu")
        for key in ("weights", "map_hash"):
            assert result[key] == baseline[key]
        for key in ("outcome", "gap_type", "path", "time", "peak_force", "first_phase"):
            assert torch.equal(result[key][: n // 2], baseline[key][: n // 2]), (
                job,
                key,
            )
    elif archived.exists():
        compare_archive(result, archived)
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".part")
    torch.save(result, temp)
    temp.replace(dest)
    return job, round(time.time() - started, 1), outcome.bincount(minlength=3).tolist()


def compare_archive(result, path):
    old = torch.load(path, weights_only=True, map_location="cpu")
    for k in ("group", "seed", "split", "mode", "map_hash", "weights", "reward"):
        assert result[k] == old[k], (path, k)
    for k in (
        "first",
        "first_time",
        "hits",
        "gap",
        "outcome",
        "time",
        "path",
        "complete",
        "first_cmd",
        "onset",
    ):
        prefix = (
            "endpoint_"
            if k in ("first", "first_time", "hits", "gap", "outcome")
            else ""
        )
        assert torch.equal(old[k], result[prefix + k]), (path, k)


def jobs():
    for group in (*REF, *REWARDS, "prefix", *BRANCHES):
        for seed in range(3):
            for split in SETS:
                yield group, seed, split, "on"
                if group in ("HC1", "Joint") or (group in BRANCHES and split == "test"):
                    yield group, seed, split, "off"
                if group == "HC1" and split == "test":
                    for mode in EXTRA:
                        yield group, seed, split, mode


def review_jobs():
    priority = (
        "HC1",
        "R00",
        "prefix",
        "Joint",
        "HB0",
        "HA1",
        "HC0",
        "HA0",
        "HB1",
        "Lag3",
    )

    def rank(job):
        g, _, sp, mode = job
        return (
            mode in EXTRA,
            sp != "test",
            priority.index(g) if g in priority else len(priority),
        )

    yield from sorted(jobs(), key=rank)
    for g in (*REWARDS, "HC1"):
        for seed in range(3):
            yield g, seed, "val", "on"


def monitor(workers=10, continuous=False):
    torch.set_num_threads(1)
    todo = [j for j in review_jobs() if not target(*j, continuous).exists()]
    pending = {}
    print("PENDING", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while todo or pending:
            for fut in list(pending):
                if fut.done():
                    print(time.ctime(), fut.result(), flush=True)
                    del pending[fut]
            for job in todo.copy():
                if len(pending) >= workers:
                    break
                w = weights(*job[:2])
                if w and w.exists():
                    pending[pool.submit(evaluate, job, continuous)] = job
                    todo.remove(job)
            if todo or pending:
                time.sleep(2)
    print("DONE", len(list(review_jobs())), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous", action="store_true")
    monitor(int(os.environ.get("EVAL_WORKERS", "10")), parser.parse_args().continuous)
