"""Replay outcome reversals without hand-picking a visually striking trajectory."""

import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .world import ROOT, SPLITS, scenario, maps, geometry
from .evaluate import controls, load, pos
from .analysis import get, save
from .figures import GREEN, ORANGE, GRID, MUTE, BLUE, header, save as savefig


def choose(bad):
    good = "on" if bad == "off" else "off"
    candidates = []
    for s in range(3):
        a = get("HC1", s, "test", bad)
        b = get("HC1", s, "test", good)
        for idx in np.where((a["outcome"] == 1) & (b["outcome"] == 0))[0]:
            if idx < 256:
                continue
            candidates.append(
                dict(
                    seed=s,
                    idx=int(idx),
                    bad=bad,
                    time=int(a["first_time"][idx]),
                    dynamic=bool(a["first"][idx, 2]),
                )
            )
    if not candidates:
        return None
    preferred = [c for c in candidates if c["dynamic"]] or candidates
    preferred.sort(key=lambda x: (x["time"], x["seed"], x["idx"]))
    item = preferred[(len(preferred) - 1) // 2]
    item.update(available=len(candidates), preferred=len(preferred))
    return item


@torch.inference_mode()
def replay(task):
    seed, mode, ids = task
    model, _, _ = load("HC1", seed)
    data = maps("test", "cpu")
    n = len(data)
    s = scenario(n)
    s.set_evaluation_layouts(("static", "moving"))
    torch.manual_seed(SPLITS["test"])
    s.env_reset_world_at(None)
    assert torch.equal(data, geometry(s))
    s.three_step_cost = 0.0
    state = model.initial(n)
    counters = torch.zeros(n, dtype=torch.bool)
    ctl = controls(mode, 0, counters, counters) if mode == "off" else None
    ref = get("HC1", seed, "test", mode)
    idlist = torch.tensor(ids)
    history = []
    for t in range(200):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        init = torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        trace = {}
        out, state = model.step(obs, state, init, trace, ctl)
        action = out[..., :2].tanh()
        base = trace["base"].tanh()
        for i, a in enumerate(s.world.agents):
            a.action.u = action[:, i].clone()
            s.env_process_action(a)
        s.pre_step()
        s.world.step()
        s.post_step()
        p = pos(s.world.agents)[idlist]
        o = pos([*s.obstacles[:4], s.blocker])[idlist]
        offsets = torch.cat((p, o), 1)[:, None] - p[:, :, None]
        radii = torch.tensor([0.2] * 4 + [0.25] * 4 + [0.19])
        d = (offsets.norm(dim=-1) - radii).masked_fill(
            torch.eye(4, 9, dtype=torch.bool), 10.0
        )
        history.append(
            dict(
                gap=d,
                agent=p,
                blocker=o[:, -1],
                act=action[idlist],
                delta=(action - base)[idlist],
                gate=trace["g"][idlist, ..., 0],
                arrived=s.done()[idlist],
            )
        )
    result = {}
    for j, index in enumerate(ids):
        row = {
            k: torch.stack([record[k][j] for record in history]).numpy()
            for k in history[0]
        }
        end = ref["time"][index]
        expected = ref["outcome"][index]
        contact = row["gap"][:end].min((1, 2)) <= 0.005
        assert (
            int(np.argmax(contact)) + 1 == ref["first_time"][index]
            if contact.any()
            else ref["first_time"][index] == -1
        )
        assert (
            1 if contact.any() else 0 if row["arrived"][:end].any() else 2
        ) == expected
        result[seed, index, mode] = row
    return result


def run():
    examples = [x for x in (choose("off"), choose("on")) if x]
    if not examples:
        return
    torch.set_num_threads(1)
    tasks = [
        (s, mode, [x["idx"] for x in examples if x["seed"] == s])
        for s in sorted({x["seed"] for x in examples})
        for mode in ("on", "off")
    ]
    raw = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(replay, tasks):
            raw.update(result)
    table = []
    fig, ax = plt.subplots(
        2,
        len(examples),
        figsize=(7.1 * len(examples), 7.6),
        squeeze=False,
        gridspec_kw=dict(height_ratios=[1.45, 1.0]),
    )
    fig.subplots_adjust(
        left=0.085, right=0.966, top=0.765, bottom=0.166, wspace=0.23, hspace=0.35
    )
    header(
        fig,
        "同权重回放  /  开启快权重后改变结局的两类回合",
        "上图追踪首撞智能体与同一对象的表面间隙。下图为开读轨迹内，快权重带来的实际动作改变量。",
    )
    for col, item in enumerate(examples):
        s, index, T, bad = [item[k] for k in ("seed", "idx", "time", "bad")]
        on = raw[s, index, "on"]
        off = raw[s, index, "off"]
        ref = raw[s, index, bad]
        gap = ref["gap"][T - 1]
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        obj = "动障" if j == 8 else "静障" if j >= 4 else "同伴"
        last = min(
            200,
            T + 10,
            *[
                int(get("HC1", s, "test", mode)["time"][index])
                for mode in ("on", "off")
            ],
        )
        sl = slice(max(0, T - 26), last)
        time = np.arange(1, 201)[sl]
        item.update(
            agent=int(i),
            obj=obj,
            index_obj=int(j),
            gap_on=float(on["gap"][T - 1, i, j]),
            gap_off=float(off["gap"][T - 1, i, j]),
        )
        title = "碰撞 → 安全到达" if bad == "off" else "安全到达 → 碰撞"
        ax[0, col].set_title(
            f"{title}   ·   种子 {s} / 运动图 {index - 256} / {obj}", loc="left"
        )
        for row in range(2):
            a = ax[row, col]
            a.axvline(T, color=MUTE, ls=":", lw=1.2)
            a.grid(axis="y", color=GRID)
            a.set_axisbelow(True)
            a.set_xlim(time.min(), time.max())
        for source, color, label in [(off, ORANGE, "关读"), (on, GREEN, "开读")]:
            a = ax[0, col]
            a.plot(time, source["gap"][sl, i, j], lw=2.2, color=color, label=label)
            a.scatter(
                T,
                source["gap"][T - 1, i, j],
                s=42,
                zorder=3,
                color=color,
                edgecolor="white",
            )
        a.axhline(0.005, color=MUTE, ls="--", lw=0.9)
        a.legend(frameon=False, ncol=2, loc="upper right")
        a.text(
            0.96,
            0.752,
            f"第 {T} 步间隙\n{item['gap_off']:.4f} → {item['gap_on']:.4f}",
            transform=a.transAxes,
            ha="right",
            va="center",
            fontsize=10.5,
            color=MUTE,
            bbox=dict(boxstyle="round,pad=.35", facecolor="#F4F7FA", edgecolor="none"),
        )
        a.set_ylabel("表面间隙")
        ax[1, col].plot(
            time, np.linalg.norm(on["delta"][sl, i], axis=-1), lw=2, color=BLUE
        )
        ax[1, col].set_ylabel("动作修正范数")
        ax[1, col].set_xlabel("仿真步")
        ax[1, col].set_ylim(bottom=0)
        for t in range(last):
            record = dict(
                seed=s,
                map=index - 256,
                step=t + 1,
                bad=bad,
                collision=T,
                agent=i,
                other=j,
            )
            for name, r in (("on", on), ("off", off)):
                record[name + "_gap"] = r["gap"][t, i, j]
                for k in ("agent", "act", "delta"):
                    for v, coord in enumerate("xy"):
                        record[name + "_" + k + "_" + coord] = r[k][t, i, v]
                record[name + "_g"] = r["gate"][t, i]
            table.append(record)
    fig.text(
        0.065,
        0.035,
        "竖线表示发生首撞的时间，横虚线表示碰撞阈值 0.005。每类优先选首撞动障的回合，按首撞时间排序后取中位样本。",
        fontsize=10,
        color=MUTE,
    )
    savefig(fig, "同图回放")
    save("case_steps", table)
    (ROOT / "tables/cases.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2)
    )
    print(examples)


if __name__ == "__main__":
    run()
