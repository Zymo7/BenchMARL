"""Historical endpoint-only audit of counterfactual reward penalties."""

from concurrent.futures import ProcessPoolExecutor
import torch

from .world import SPLITS, scenario, geometry, maps, REWARDS, predict
from .evaluate import load, pos, archive_target
from .analysis import LAYOUT, save


@torch.inference_mode()
def replay(job):
    group, seed = job
    actor, _, _ = load(group, seed)
    data = maps("test", "cpu")
    n = len(data)
    s = scenario(n)
    s.set_evaluation_layouts(("static", "moving"))
    torch.manual_seed(SPLITS["test"])
    s.env_reset_world_at(None)
    assert torch.equal(geometry(s), data)
    s.three_step_cost = 0.0
    state = actor.initial(n)
    valid = torch.ones(n, dtype=torch.bool)
    hit_at = torch.full((n,), -1, dtype=torch.long)
    incident = torch.zeros(n, 4, dtype=torch.bool)
    radius = (
        torch.tensor([0.2] * 4 + [0.25] * 4 + [0.19])
        .expand(4, 9)
        .masked_fill(torch.eye(4, 9, dtype=torch.bool), -torch.inf)
    )
    seq = []
    for t in range(200):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        trace = {}
        out, state = actor.step(
            obs, state, torch.full((n, 1, 1), t == 0, dtype=torch.bool), trace
        )
        cmd = out[..., :2].tanh()
        base = trace["base"].tanh()
        active = (~s.goal_reached) & valid[:, None]
        act = cmd * (~s.goal_reached)[..., None]
        p = pos(s.world.agents)
        other = pos([*s.obstacles[:4], s.blocker])

        def clearance(u, h):
            return predict(
                p, obs[..., :2], u, other, s.blocker_velocity, radius, h, 0.03
            )[1]

        margins = {h: clearance(act, h) for h in (3, 5)}
        cost = torch.stack(
            [(1 - margins[h] / m).clamp(0, 1) for h, m in REWARDS.values()], dim=-1
        )
        gain = margins[5] - clearance(base * (~s.goal_reached)[..., None], 5)
        for i, a in enumerate(s.world.agents):
            a.action.u = cmd[:, i].clone()
            s.env_process_action(a)
        s.pre_step()
        s.world.step()
        s.post_step()
        contact = s.peer_contact | s.obstacle_contact
        fresh = contact.any(1) & valid
        incident[fresh] = contact[fresh]
        hit_at[fresh] = t + 1
        valid &= ~(s.done() | fresh)
        seq.append((active, cost, trace["g"][..., 0], (cmd - base).norm(dim=-1), gain))
    reference = torch.load(archive_target(group, seed, "test", "on"), weights_only=True)
    assert torch.equal(hit_at, reference["first_time"])
    active, cost, gate, delta, gain = map(torch.stack, zip(*seq))
    step = torch.arange(200)[:, None]
    distance = (hit_at[None] - step)[..., None]
    imminent = (distance > 0) & (distance <= 5) & incident[None]
    results = []
    for layout, sl in LAYOUT.items():
        select = torch.zeros(n, dtype=torch.bool)
        select[sl] = True
        m = active & select[None, :, None]
        masks = {
            "active": m,
            "pre_5": m & imminent,
            "no_first_5": m & ~imminent,
            "safe": m & (reference["outcome"] == 0)[None, :, None],
        }
        for k in (5, 3, 1):
            masks["T-" + str(k)] = m & incident[None] & (distance == k)
        for label, mask in masks.items():
            nobs = int(mask.sum())
            row = dict(
                group=group,
                seed=seed,
                layout=layout,
                window=label,
                n=nobs,
                gate_sum=gate[mask].double().sum().item(),
                gate_any=(gate[mask] > 0).sum().item(),
                gate_high=(gate[mask] >= 0.5).sum().item(),
                delta_sum=delta[mask].double().sum().item(),
                p5_gain_sum=gain[mask].double().sum().item(),
            )
            for i, g in enumerate(REWARDS):
                vals = cost[..., i][mask]
                row[g + "_active"] = int((vals > 0).sum())
                row[g + "_sum"] = 0.02 * vals.double().sum().item()
            results.append(row)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = sum(
            pool.map(replay, [(g, s) for g in ("R00", "HC1") for s in range(3)]), []
        )
    save("lead", rows)
    print("Matched first contact on all six traces.")
    for g in ("R00", "HC1"):
        for w in ("active", "T-5", "T-3", "T-1", "safe"):
            block = [
                x
                for x in rows
                if x["group"] == g and x["layout"] == "moving" and x["window"] == w
            ]
            n = sum(x["n"] for x in block)
            print(
                g,
                w,
                n,
                {
                    k: round(sum(x[k] for x in block) / n, 6)
                    for k in [
                        "gate_any",
                        "gate_high",
                        "delta_sum",
                        "p5_gain_sum",
                        *[r + "_active" for r in REWARDS],
                    ]
                },
            )
