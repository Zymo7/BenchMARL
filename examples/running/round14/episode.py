"""Recreate the round 14 positive case and perform paired, time-local ablations."""

import csv
from itertools import product
import numpy as np
import torch
from .analysis import get
from .evaluate import load, pos
from .world import ROOT, SPLITS, scenario, maps, geometry

DEST = ROOT / "回放_HC1_运动图52"
SEED, INDEX, FOCUS, EVENT = 1, 308, 2, 46
LIMIT = 200
ONES = (1, 2, 3, 4)


def conditions():
    # 1-based, inclusive simulation steps and agent labels.
    for disabled in product([False, True], repeat=4):
        yield "off", tuple(i for i, v in zip(ONES, disabled) if v), 1, LIMIT
    for agent in ONES:
        for t in range(1, EVENT + 1):
            yield "off", (agent,), t, t
            yield "freeze", (agent,), t, t
        for a, b in [
            (1, 14),
            (15, 19),
            (20, 27),
            (28, 31),
            (32, 35),
            (36, 39),
            (40, 43),
            (44, 46),
            (36, 46),
        ]:
            yield "off", (agent,), a, b
    for t in range(1, EVENT + 1):
        yield "off", (FOCUS + 1,), 1, t
        yield "off", (FOCUS + 1,), t, LIMIT


def output(name, rows):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replicate(s, data):
    s.set_evaluation_layouts(("static", "moving"))
    torch.manual_seed(SPLITS["test"])
    s.env_reset_world_at(None)
    assert torch.equal(data, geometry(s))
    # Duplicate exactly the original episode, retaining the evaluation batch size.
    for a in [*s.world.agents, *s.goals, *s.obstacles, s.blocker]:
        a.state.pos[:] = a.state.pos[INDEX].clone()
    for field in (
        "scans",
        "layout_index",
        "rotation",
        "phase_offset",
        "speed",
        "goal_distance",
    ):
        x = getattr(s, field)
        x[:] = x[INDEX].clone()
    assert torch.equal(geometry(s), data[INDEX].expand_as(data))
    assert not s.kind.any() and s.enabled.all() and s.dt == 0.1
    s.three_step_cost = 0


@torch.inference_mode()
def simulate(timing=False):
    torch.set_num_threads(1)
    model, _, _ = load("HC1", SEED)
    data = maps("test", "cpu")
    n = len(data)
    s = scenario(n)
    replicate(s, data)
    cond = list(conditions())
    if timing:
        cond = cond[:16]
        for kind, ids in [
            ("off", (1,)),
            ("off", (1, 3)),
            ("freeze", (1,)),
            ("freeze", (3,)),
            ("freeze", (1, 3)),
        ]:
            for step in range(1, EVENT + 1):
                cond.extend([(kind, ids, 1, step), (kind, ids, step, LIMIT)])
        assert len(cond) <= n
    else:
        assert len(cond) == n
    mask = {
        k: torch.zeros(LIMIT, n, 4, 1, dtype=torch.bool)
        for k in ("off", "freeze", "clear", "shuffle")
    }
    for j, (kind, agents, a, b) in enumerate(cond):
        for i in agents:
            mask[kind][a - 1 : b, j, i - 1] = True

    state = model.initial(n)
    start = pos(s.world.agents)[0].numpy()
    goals = pos(s.goals)[0].numpy()
    fixed = pos(s.obstacles)[0, :3].numpy()
    block0 = s.blocker.state.pos[0].clone().numpy()
    hist = []
    local = {}
    for t in range(LIMIT):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        reset = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        active = ~s.goal_reached
        trace = {}
        prev = state["E"][0]
        logits, state = model.step(
            obs, state, reset, trace, {k: v[t] for k, v in mask.items()}
        )
        act = logits[..., :2].tanh()
        for i, a in enumerate(s.world.agents):
            a.action.u = act[:, i].clone()
            s.env_process_action(a)
        u = torch.stack([a.action.u for a in s.world.agents], 1)
        base = trace["base"][0].tanh() * active[0, :, None]
        delta = u[0] - base
        s.pre_step()
        s.world.step()
        s.post_step()
        p = pos(s.world.agents)
        v = torch.stack([a.state.vel for a in s.world.agents], 1)
        gap = (p - s.blocker.state.pos[:, None]).norm(dim=-1) - 0.1 - 0.09
        nearest = torch.minimum(
            gap,
            torch.minimum(
                (torch.cdist(p, p) - 0.2).masked_fill(s.self_mask, torch.inf).amin(-1),
                (torch.cdist(p, pos(s.obstacles)) - 0.1 - 0.15).amin(-1),
            ),
        )
        retained = prev * (1 - trace["fE"][0])[:, None, :] * active[0, :, None, None]
        new = state["E"][0]
        hist.append(
            dict(
                obs=obs[:16].clone(),
                p=p,
                v=v,
                gap=gap,
                nearest=nearest,
                arrived=s.goal_reached.clone(),
                u=u,
                blocker=s.blocker.state.pos[0].clone(),
                active=active[0],
                base=base,
                delta=delta,
                g=trace["g"][0, :, 0],
                eta=trace["etaE"][0],
                r=trace["rE"][0],
                E=new,
                change=(new - prev).norm(dim=(-2, -1)),
                write=(new - retained).norm(dim=(-2, -1)),
                novelty=trace["nE"][0],
            )
        )
        if timing and t + 1 == EVENT:
            break
        if s.done().all():
            break
    res = {k: torch.stack([row[k] for row in hist]).numpy() for k in hist[0]}
    if timing:
        g = res["gap"][-1, :, FOCUS]
        assert np.isclose(g[0], 0.009271301) and np.isclose(g[15], 0.004351862)
        output(
            "时间窗复核.csv",
            [
                dict(
                    mode=k,
                    agents="".join(map(str, ids)) or "none",
                    start=a,
                    stop=b,
                    A3_gap46=g[j],
                    hit_by46=bool(res["nearest"][:, j].min() <= 0.005),
                )
                for j, (k, ids, a, b) in enumerate(cond)
            ],
        )
        return
    np.savez_compressed(
        DEST / "开关组合前46步.npz",
        **{k: res[k][:EVENT, :16] for k in ("obs", "u", "v", "p", "gap")},
    )
    del res["obs"]
    done = res["arrived"].all(-1)
    duration = np.where(done.any(0), done.argmax(0) + 1, len(done))
    live = np.arange(len(done))[:, None] < duration
    closest = np.where(live, res["nearest"].min(-1), np.inf)
    contact = closest <= 0.005
    first = np.where(contact.any(0), contact.argmax(0) + 1, -1)
    end = int(duration[0])
    assert end == duration[15] == 148
    for j, mode in [(0, "on"), (15, "off")]:
        ref = get("HC1", SEED, "test", mode)
        assert (
            ref["time"][INDEX] == duration[j] and ref["first_time"][INDEX] == first[j]
        )
        assert ref["gap"][INDEX] == closest[:, j].min()
        assert np.array_equal(ref["first_cmd"][INDEX], res["u"][ref["onset"][INDEX], j])
        assert done[end - 1, j] and ref["outcome"][INDEX] == int(first[j] > 0)
    assert first[15] == EVENT and first[0] == -1
    gap46 = res["gap"][EVENT - 1, :, FOCUS]
    rows = []
    for j, (kind, agents, a, b) in enumerate(cond):
        row = dict(
            mode=kind,
            agents="".join(str(i) for i in agents) or "none",
            start=a,
            stop=b,
            A3_gap46=gap46[j],
            on_minus_case_gap46=gap46[0] - gap46[j],
            team_min_gap=closest[:, j].min(),
            first_hit=first[j],
            end=duration[j],
            outcome="hit" if first[j] > 0 else "safe" if done[-1, j] else "timeout",
        )
        for key in ["u", "v", "p"]:
            row["direct_" + key] = ""
        if len(agents) == 1 and a == b:
            i = agents[0] - 1
            assert np.array_equal(res["p"][: a - 1, j], res["p"][: a - 1, 0])
            for key in ["u", "v", "p"]:
                diff = res[key][a - 1, 0, i] - res[key][a - 1, j, i]
                row["direct_" + key] = np.linalg.norm(diff)
                if kind == "freeze":
                    assert row["direct_" + key] == 0
                elif key == "u":
                    assert np.array_equal(diff, res["delta"][a - 1, i])
        rows.append(row)
    output("配对干预.csv", rows)
    for key, values in res.items():
        if key in ("u", "v", "p", "nearest", "arrived", "gap"):
            local["off_" + key] = values[:end, 15]
            values = values[:, 0]
        local[key] = values[:end]
    local.update(
        start=start,
        goals=goals,
        fixed=fixed,
        block0=block0,
        norm=np.linalg.norm(local["E"], axis=(-2, -1)),
        du=np.linalg.norm(local["delta"], axis=-1),
        dp=np.linalg.norm(local["p"] - local["off_p"], axis=-1),
    )
    # Check both traces against the original unmodified VMAS replay, before rounding.
    with (ROOT / "tables/case_steps.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["map"]) != INDEX - 256:
                continue
            t = int(row["step"]) - 1
            for mode, prefix in (("on", ""), ("off", "off_")):
                for name, field in (("agent", "p"), ("act", "u")):
                    target = [float(row[f"{mode}_{name}_{coord}"]) for coord in "xy"]
                    np.testing.assert_allclose(
                        local[prefix + field][t, FOCUS], target, rtol=0, atol=5.1e-7
                    )
    np.savez_compressed(DEST / "快权重与轨迹.npz", **local)
    rows = []
    for t in range(end):
        for i in range(4):
            row = dict(step=t + 1, seconds=(t + 1) / 10, agent=f"A{i + 1}")
            for k in (
                "active",
                "arrived",
                "norm",
                "change",
                "write",
                "g",
                "du",
                "nearest",
                "gap",
                "off_gap",
                "dp",
            ):
                row[k] = local[k][t, i]
            for k in ("eta", "r", "novelty"):
                row[k + "_mean"] = local[k][t, i].mean()
            for k in ("base", "delta", "u", "v", "p", "off_u", "off_v", "off_p"):
                for j, coord in enumerate("xy"):
                    row[k + "_" + coord] = local[k][t, i, j]
            row["blocker_x"], row["blocker_y"] = local["blocker"][t]
            rows.append(row)
    output("四智能体逐步记录.csv", rows)
    print(
        f"{len(cond)} paired conditions. On/off verified with the original test. End step {end}."
    )


@torch.inference_mode()
def check_beams():
    """Change one current return only. No modified observation enters a rollout."""
    torch.set_num_threads(1)
    model, _, _ = load("HC1", SEED)
    data = np.load(DEST / "开关组合前46步.npz")
    probes = [(36, 18, 2), (36, 18, 15), (39, 22, 8), (41, 23, 8), (44, 24, 8)]
    cmds = []
    state = model.initial(512)
    for t in range(1, EVENT + 1):
        obs = torch.from_numpy(data["obs"][t - 1, 0]).expand(512, -1, -1).clone()
        reset = torch.full((512, 1, 1), t == 1, dtype=torch.bool)
        trace = {}
        out, nextstate = model.step(obs, state, reset, trace)
        action = out[0, FOCUS, :2].tanh().numpy()
        np.testing.assert_array_equal(action, data["u"][t - 1, 0, FOCUS])
        for step, beam, j in probes:
            if t != step:
                continue
            other = data["obs"][t - 1, j, FOCUS, -32 + beam]
            current = obs[0, FOCUS, -32 + beam].item()
            swapped = obs.clone()
            swapped[:, FOCUS, -32 + beam] = float(other)
            alt, _ = model.step(swapped, state, reset)
            new = alt[0, FOCUS, :2].tanh().numpy()
            row = dict(
                step=t,
                beam_1based=beam + 1,
                off_agents=("3" if j == 2 else "1" if j == 8 else "1234"),
                original_echo=current,
                paired_echo=other,
            )
            for k, vec in (
                ("on", action),
                ("swapped", new),
                ("paired", data["u"][t - 1, j, FOCUS]),
                ("same_base", trace["base"][0, FOCUS].tanh().numpy()),
            ):
                row[k + "_x"], row[k + "_y"] = vec
            cmds.append(row)
        state = nextstate
    output("单束雷达复核.csv", cmds)


@torch.inference_mode()
def physics():
    """Replay recorded actions and sample VMAS before and after every integration."""
    torch.set_num_threads(1)
    data = np.load(DEST / "快权重与轨迹.npz")
    bank = maps("test", "cpu")
    s = scenario(len(bank))
    replicate(s, bank)
    # No new actions are inferred, so no scans are needed in this replay.
    s.scan = lambda agent: s.scans[:, 0, -1]
    integrate = s.world._integrate_state
    focus = s.world.agents[FOCUS]
    log = []

    def sample(sub, force=None):
        p = focus.state.pos[:2]
        vel = focus.state.vel[:2]
        b = s.blocker.state.pos[:2]
        gap = (p - b).norm(dim=-1) - 0.1 - 0.09
        for j, mode in enumerate(("on", "off")):
            log.append(
                dict(
                    mode=mode,
                    step=t + 1,
                    substep=sub,
                    agent_x=p[j, 0].item(),
                    agent_y=p[j, 1].item(),
                    blocker_x=b[j, 0].item(),
                    blocker_y=b[j, 1].item(),
                    gap=gap[j].item(),
                    vx=vel[j, 0].item(),
                    vy=vel[j, 1].item(),
                    extra_force=force[j].item() if force is not None else "",
                )
            )

    def record(entity, substep):
        integrate(entity, substep)
        if entity is focus:
            force = (s.world.forces_dict[focus][:2] - focus.action.u[:2]).norm(dim=-1)
            sample(substep + 1, force)

    s.world._integrate_state = record
    for t in range(len(data["p"])):
        for i, a in enumerate(s.world.agents):
            action = torch.tensor(np.stack([data["u"][t, i], data["off_u"][t, i]]))
            a.action.u = action.repeat(len(bank) // 2, 1)
            s.env_process_action(a)
        s.pre_step()
        sample(0)
        s.world.step()
        s.post_step()
        p = pos(s.world.agents)
        for j, k in enumerate(("p", "off_p")):
            np.testing.assert_array_equal(p[j].numpy(), data[k][t])
    output("A3物理子步.csv", log)
    for row in log:
        if row["step"] in (46, 47) and row["mode"] == "on":
            print(
                row["step"], row["substep"], row["gap"], row["vx"], row["extra_force"]
            )


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    simulate(timing=True)
    simulate()
    check_beams()
    physics()
