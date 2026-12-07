"""Unified comparison across all ENN/GRU runs in examples/outputs.

Prints one row per run with the factors that were varied (actor, obs mode,
penalty strength, learning rate) plus the measured behaviour, so the effect
of each factor can be read off directly.

Usage:
    python examples/compare_enn_factor_table.py            # auto-discover runs
    python examples/compare_enn_factor_table.py <label:path> ...
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmarl.experiment import Experiment

N = 300
T = 200
GOAL_R = 0.10


def find_scalars_dir(run_dir):
    """Locate the inner scalars/ dir of a run.

    The inner directory keeps the name the run had when it was created, so it
    does not match the (possibly renamed) outer folder. Glob instead.
    """
    for cand in sorted(glob.glob(os.path.join(run_dir, "*", "scalars"))):
        return cand
    return None


def read_hparams(run_dir):
    """Pull the factor settings out of the hparams dump."""
    inner = None
    for cand in os.listdir(run_dir):
        p = os.path.join(run_dir, cand)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "texts", "hparams0.txt")):
            inner = p
            break
    if inner is None:
        return {}
    txt = open(os.path.join(inner, "texts", "hparams0.txt")).read()
    out = {}
    for key in ["obs_mode", "nearest_k", "goal_bonus_mode", "agent_collision_penalty",
                "obstacle_proximity_penalty", "lr", "hidden_size"]:
        m = re.search(rf"'{key}': ([^,}}]+)", txt)
        if m:
            out[key] = m.group(1).strip()
    mc = re.search(r"model_config: \{.*?'hidden_size': (\d+)", txt)
    if mc:
        out["hidden_size"] = mc.group(1)
    out["_inner"] = inner
    return out


def diagnose(ckpt, run_dir):
    exp = Experiment.reload_from_file(ckpt, experiment_patch={
        "loggers": [], "evaluation": False, "create_json": False,
        "render": False, "evaluation_episodes": N,
        # Runs trained with --device cuda: evaluate on CPU like the rest.
        "sampling_device": "cpu", "train_device": "cpu",
        "buffer_device": "cpu", "restore_map_location": "cpu"})
    env = exp.test_env
    scen = env.scenario
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        td = env.rollout(T, policy=exp.policy, auto_cast_to_device=True,
                         break_when_any_done=False)
    o = td["next", "agents", "observation"][:, :, 0]
    dg = o[..., 4:6].norm(dim=-1)
    sp = o[..., 2:4].norm(dim=-1)
    r = td["next", "agents", "reward"][:, :, 0, 0]
    term = td["next", "terminated"][:, :, 0].float()
    idx = term.argmax(1)
    idx = torch.where(term.any(1), idx, torch.full_like(idx, T - 1))
    mask = torch.arange(T)[None] <= idx[:, None]
    reached = (dg < GOAL_R).any(1)
    opos = torch.stack([x.state.pos for x in scen.obstacles], 1)
    surf = (o[..., 0:2].unsqueeze(2) - opos.unsqueeze(1)).norm(dim=-1) - scen.obstacle_radius
    min_surf = surf.min(-1).values
    dither = (dg < 0.20) & (sp < 0.12)
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        t2 = exp.test_env.reset()
        t2 = exp.policy(t2)
    scale = t2["agents", "scale"].mean().item()
    kl = ent = None
    scalars = find_scalars_dir(run_dir)
    if scalars:
        for nm, key in [("train_agents_kl_approx", "kl"), ("train_agents_entropy", "ent")]:
            f = os.path.join(scalars, f"{nm}.csv")
            if os.path.exists(f):
                a = np.loadtxt(f, delimiter=",", ndmin=2)
                v = a[-20:, 1].mean()
                if key == "kl":
                    kl = v
                else:
                    ent = v
    return dict(
        obs_dim=o.shape[-1],
        reach=reached.float().mean().item(),
        ret=(r * mask).sum(1).mean().item(),
        coll=((r < -0.05) & mask).sum(1).float().mean().item(),
        min_surf=min_surf[mask].mean().item(),
        near_surf=(min_surf <= 0.25).sum(1).float().mean().item(),
        len=idx.float().mean().item(),
        speed=((o[..., 2:4].norm(dim=-1)) * mask).sum(1).div(mask.sum(1)).mean().item(),
        dither=dither[dg < 0.30].float().mean().item(),
        scale=scale, kl=kl, ent=ent,
    )


def short_label(folder):
    """Strip the constant prefix so the informative suffix is visible."""
    b = os.path.basename(folder)
    b = re.sub(r"^ippo_navigation_obs_avoidance_(engrammodel|grumodel|gru)__", "", b)
    b = re.sub(r"_[0-9a-f]{8}_", " ", b)
    return b.replace("ippo_navigation_obs_avoidance_", "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="label:path (default: auto-discover)")
    p.add_argument("--only-latest", action="store_true")
    args = p.parse_args()

    if args.runs:
        runs = [r.split(":", 1) for r in args.runs]
    else:
        runs = []
        for d in sorted(glob.glob("examples/outputs/ippo_navigation_obs_avoidance_*")):
            if not os.path.isdir(d):
                continue
            ck = sorted(glob.glob(os.path.join(d, "checkpoints", "checkpoint_*.pt")),
                        key=lambda x: int(re.findall(r"(\d+)", os.path.basename(x))[-1]))
            if not ck:
                continue
            runs.append((short_label(d), ck[-1]))

    hdr = (f"{'run':<52}{'obs':>5}{'pen':>9}{'lr':>8}{'act':>5}"
           f"{'reach':>7}{'ret':>7}{'coll':>6}{'surf':>7}{'near':>6}"
           f"{'len':>5}{'dither':>7}{'scale':>7}{'KL':>7}{'ent':>7}")
    print(hdr)
    print("-" * len(hdr))
    for label, ckpt in runs:
        run_dir = os.path.dirname(os.path.dirname(ckpt))
        hp = read_hparams(run_dir)
        try:
            d = diagnose(ckpt, run_dir)
        except Exception as e:
            print(f"{label[:51]:<52} ERROR {type(e).__name__}: {str(e)[:40]}")
            continue
        actor = "GRU" if "gru" in os.path.basename(run_dir) else "ENN"
        pen = f"{hp.get('agent_collision_penalty','?')}/{hp.get('obstacle_proximity_penalty','?')}"
        # obs_mode is missing from the hparams of runs started before the
        # option existed; infer it from the observation width.
        obs = hp.get("obs_mode")
        if not obs or obs == "?":
            obs = {9: "near", 15: "nk", 22: "lid16"}.get(d["obs_dim"], str(d["obs_dim"]))
        print(f"{label[:51]:<52}{obs:>5}{pen:>9}"
              f"{hp.get('lr','?'):>8}{actor:>5}"
              f"{d['reach']:>7.3f}{d['ret']:>7.2f}{d['coll']:>6.2f}"
              f"{d['min_surf']:>7.3f}{d['near_surf']:>6.1f}{d['len']:>5.0f}"
              f"{d['dither']*100:>6.1f}%{d['scale']:>7.3f}"
              f"{(d['kl'] if d['kl'] is not None else float('nan')):>7.2f}"
              f"{(d['ent'] if d['ent'] is not None else float('nan')):>7.2f}")


if __name__ == "__main__":
    main()
