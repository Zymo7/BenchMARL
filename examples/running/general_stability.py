"""Opt-in IPPO diagnostics for the general navigation replay."""

import csv
import torch


def actor_lr(lr, frames, total, schedule):
    if schedule == "L0":
        return lr
    start = 4096 if schedule == "L1" else 1500000
    if schedule not in ("L1", "L2") or total <= start:
        raise ValueError("Invalid decay schedule or horizon")
    progress = min(1.0, max(0.0, (frames - start) / (total - start)))
    return lr * (1 - 0.9 * progress)


def instrument(exp, stream, mode, lr, schedule="L0"):
    loss = exp.losses["agents"]
    actor = exp.optimizers["agents"]["loss_objective"]
    original = loss._log_weight
    clip = exp._grad_clip
    step = actor.step
    writer = csv.writer(stream)
    writer.writerow(
        "frames,kl,max_log_ratio,min_log_ratio,old_logp,adv,loc,scale,action,grad64,grad32,lr,skip,finite".split(
            ","
        )
    )
    row = []
    guarded = mode in ("S3", "S4", "S6")

    def weight(td, *args, **kwargs):
        result = original(td, *args, **kwargs)
        w, dist, kl = result
        with torch.no_grad():
            i = w.argmax()
            keys = loss.tensor_keys

            def sample(k):
                return td.get(k).reshape(w.numel(), -1)[i].tolist()

            row[:] = [
                exp.total_frames,
                kl.mean().item(),
                w.max().item(),
                w.min().item(),
                sample(keys.sample_log_prob)[0],
                sample(keys.advantage)[0],
                dist.loc.reshape(w.numel(), -1)[i].tolist(),
                dist.scale.reshape(w.numel(), -1)[i].tolist(),
                sample(keys.action),
            ]
        return result

    def norm(opt):
        if opt is not actor:
            return clip(opt)
        grads = [
            p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None
        ]
        flat = torch.cat([g.flatten() for g in grads])
        n = flat.double().norm().item()
        if guarded and (not torch.isfinite(flat).all() or n > 1e18):
            raw = flat.norm().item()
            for g in grads:
                g.zero_()
        else:
            raw = clip(opt)
        row.extend([n, raw])
        return raw

    def update(*args, **kwargs):
        if schedule != "L0":
            for g in actor.param_groups:
                g["lr"] = actor_lr(
                    lr, exp.total_frames, exp.config.max_n_frames, schedule
                )
        elif mode in ("S2", "S4", "S6"):
            for g in actor.param_groups:
                g["lr"] = lr * max(0.1, 1 - 0.9 * exp.total_frames / 1503232)
        skip = (guarded and not row[9] <= 1e18) or (
            mode in ("S1", "S4", "S6") and not (row[1] <= 0.02 and row[2] <= 5)
        )
        if not skip:
            step(*args, **kwargs)
        finite = all(
            torch.isfinite(p).all() for g in actor.param_groups for p in g["params"]
        )
        writer.writerow(row + [actor.param_groups[0]["lr"], int(skip), int(finite)])

    loss._log_weight = weight
    exp._grad_clip = norm
    actor.step = update
