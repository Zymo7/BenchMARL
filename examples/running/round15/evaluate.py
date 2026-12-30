"""Run native VMAS on paired holdouts. No updates to learned parameters."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import time
import torch
from benchmarl.environments.vmas._multi_navigation_scenario import Scenario as Base
from benchmarl.models.avoidance import Avoidance
from ..round14.world import scenario
from ..round14.collision import CollisionRecorder, positions
from .maps import maps, ROOT, GROUPS, digest
from .window import WindowPolicy


def environment(m):
    n = len(m)
    s = scenario(n)
    s.fixed_layouts = torch.zeros(n, dtype=torch.long)
    torch.manual_seed(155019)
    s.env_reset_world_at(None)
    assert s.enabled.all() and not s.kind.any()
    # The same radius-0.09 disc is frozen on the paired stationary map.
    s.layout_index.copy_(torch.where((m[:, 0] == 0) | (m[:, 0] == 2), 0, 3))
    s.phase_offset.copy_(m[:, 25])
    s.speed.copy_(m[:, 26])
    s.rotation[:, 1] = m[:, 27:29]
    s.rotation[:, 0] = torch.stack((m[:, 28], -m[:, 27]), 1)
    obstacles = torch.full((n, len(s.obstacles), 2), 9.0)
    obstacles[:, :4] = m[:, 17:25].reshape(n, 4, 2)
    Base._place(
        s,
        slice(None),
        None,
        m[:, 1:9].reshape(n, 4, 2).clone(),
        m[:, 9:17].reshape(n, 4, 2).clone(),
        obstacles,
    )
    for i, a in enumerate(s.world.agents):
        s.scans[:, i] = s.scan(a)[:, None]
    return s


def actor_for(g, seed):
    if g == "prefix":
        file = ROOT / "runs" / f"R00-{seed}" / "prefix.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)["actor"]
    else:
        file = ROOT / "runs" / f"{g}-{seed}" / "actor.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
    model = (
        WindowPolicy() if g == "Lag3D4" else Avoidance("Lag3" if g == "Lag3" else "P3")
    )
    model.load_state_dict(state)
    if g in GROUPS[1:]:
        base = actor_for("prefix", seed)[0].state_dict()
        assert all(torch.equal(v, state[k]) for k, v in base.items())
    return model.eval(), hashlib.sha256(file.read_bytes()).hexdigest()


@torch.inference_mode()
def run(job):
    g, seed = job
    actor, h = actor_for("Lag3D4" if g == "zeroD" else g, seed)
    if g == "zeroD":
        actor.banks["E"].D.zero_()
    m = maps("test", "cpu")
    n = len(m)
    s = environment(m)
    s.three_step_cost = 0
    state = actor.initial(n)
    live = torch.ones(n, dtype=torch.bool)
    duration = torch.zeros(n, dtype=torch.long)
    path = torch.zeros(n)
    recorder = CollisionRecorder(s, continuous=True)
    for t in range(200):
        obs = torch.stack([s.observation(a) for a in s.world.agents], 1)
        out, state = actor.step(
            obs, state, torch.full((n, 1, 1), t == 0, dtype=torch.bool)
        )
        u = out[..., :2].tanh()
        assert u.isfinite().all()
        old = positions(s.world.agents)
        for i, a in enumerate(s.world.agents):
            a.action.u = u[:, i].clone()
            s.env_process_action(a)
        recorder.advance(live, t + 1)
        path += (positions(s.world.agents) - old).norm(dim=-1).mean(1) * live
        duration += live.long()
        live &= ~s.done()
        if not live.any():
            break
    result = recorder.result(~live)
    # Map geometry and outcome flags distinguish the small disc from its motion.
    result.update(
        group=g,
        seed=seed,
        weights=h,
        map_hash=digest(m),
        duration=duration,
        path=path,
        complete=~live,
    )
    folder = ROOT / "eval"
    folder.mkdir(exist_ok=True)
    p = folder / f"{g}-{seed}.pt"
    torch.save(result, p.with_suffix(".tmp"))
    p.with_suffix(".tmp").replace(p)
    return job, (result["outcome"].view(6, -1) == 0).sum(1).tolist()


def main(groups=(*GROUPS, "prefix", "zeroD")):
    torch.set_num_threads(1)
    todo = [
        (g, i)
        for g in groups
        for i in range(3)
        if not (ROOT / "eval" / f"{g}-{i}.pt").exists()
    ]
    pending = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        while todo or pending:
            for job in todo.copy():
                g, i = job
                model = "Lag3D4" if g == "zeroD" else g
                p = (
                    ROOT
                    / "runs"
                    / (
                        f"R00-{i}/prefix.pt"
                        if g == "prefix"
                        else f"{model}-{i}/actor.pt"
                    )
                )
                if p.exists():
                    pending.append(pool.submit(run, job))
                    todo.remove(job)
            for f in pending.copy():
                if f.done():
                    print(time.ctime(), f.result(), flush=True)
                    pending.remove(f)
            if pending or todo:
                time.sleep(3)


if __name__ == "__main__":
    main()
