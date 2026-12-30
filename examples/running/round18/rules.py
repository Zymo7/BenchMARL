"""Causal sector memory. A forecast from t can first affect the read at t+1."""

import torch
from torch import nn

from benchmarl.models.navigation_memory import Association, bounded_write


def effective_rank(w):
    s = torch.linalg.svdvals(w)
    p = s / s.sum(-1, keepdim=True).clamp_min(1e-12)
    return (-(p * p.clamp_min(1e-12).log()).sum(-1)).exp() * (s[..., 0] > 0)


class EnvMemory(nn.Module):
    def __init__(
        self,
        timing="T1",
        direction="D1",
        magnitude="M1",
        *,
        eta0=0.1,
        lam=2 ** (-1 / 15),
        delta=0.0,
        cap=0.3,
        abc=False,
        pure=False,
    ):
        super().__init__()
        if (
            timing not in ("T0", "T1", "T2", "T5", "T7")
            or direction not in ("D0", "D1", "D2", "D5", "D8")
            or magnitude not in ("M0", "M1", "M3", "M4", "M6", "M7")
        ):
            raise ValueError((timing, direction, magnitude))
        self.timing, self.direction, self.magnitude = timing, direction, magnitude
        self.eta0, self.lam, self.delta, self.cap = eta0, lam, delta, cap
        self.pure = pure
        self.key = nn.Linear(16, 16)
        if timing == "T5":
            self.keep = nn.Sequential(nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 1))
            nn.init.constant_(self.keep[-1].bias, 1.8)
        self.abc = Association("E", "000") if abc else None

    @staticmethod
    def reset():
        return {}

    def keys(self, x):
        return nn.functional.normalize(self.key(x).tanh(), dim=-1, eps=1e-4)

    def forward(
        self,
        x,
        raw,
        state,
        *,
        base=0.0,
        gain=1.0,
        tick=None,
        reset=False,
        active=None,
        dist=None,
        key=None,
        trace=True,
    ):
        if reset:
            state = {}
        i = state.get("tick", 0)
        if (tick is not None and i != tick) or not 0 <= i < 200:
            raise ValueError("out-of-order observation")
        if dist is None:
            dist = 1 - raw[:, 20:52].unflatten(-1, (8, 4)).amax(-1)
        if key is None:
            key = self.keys(x)
        quality = raw[:, 60:68]
        p = state.get("pending")
        if i and (not p or p["tick"] != i - 1):
            raise ValueError("corrupt pending forecast")
        if p is None:
            zero = torch.zeros_like(dist)
            p = dict(key=torch.zeros_like(key), dist=dist, forecast=dist, read=zero)
            state = dict(W=x.new_zeros(len(x), 16, 8), count=zero, visit=zero)
        valid = (quality > 0) & (i > 0)
        if active is not None:
            valid = valid & active.reshape(-1, 1)
        if "active" in p:
            valid = valid & p["active"].reshape(-1, 1)
        prior = p["key"]
        e = ((dist - p["forecast"]) * 10).clamp(-2, 2)
        g = valid.to(x.dtype)
        lam = self.lam
        if self.timing in ("T2", "T5"):
            g = g * (e.abs() > self.delta)
        if self.timing == "T5":
            novelty = raw[:, 68:76]
            g = g * novelty * (1 - dist)
            features = torch.stack((e.abs(), dist, quality, novelty, raw[:, 52:60]), -1)
            lam = self.keep(features).squeeze(-1).sigmoid()
        value = e
        if self.direction == "D0":
            value = dist - p["dist"]
        elif self.direction == "D2":
            value = e.tanh()
        elif self.direction == "D5":
            value = -e
        elif self.direction == "D8":
            value = e - p["read"]
        visit = state["visit"]
        eta = self.eta0 * e.abs()
        if self.magnitude == "M0" or self.pure:
            eta = torch.full_like(e, self.eta0)
        elif self.magnitude == "M3":
            # Consecutive similar writes accumulate discounted sector visits.
            eta = eta * quality / (1 + visit)
            visit = (visit + g) * (key * prior).sum(
                -1, keepdim=True
            ).square().clamp_max(1)
        elif self.magnitude == "M4":
            eta = eta.clamp_max(self.cap)
        elif self.magnitude == "M6":
            eta = self.eta0 * e.sign()
        u = prior.unsqueeze(-1)
        activity = u * value.unsqueeze(1)
        if self.abc is not None:
            a = self.abc
            activity = (a.A * activity + a.B * u + (a.C * value).unsqueeze(1)).tanh()
        change = (eta * g).unsqueeze(1) * activity
        feedback = None
        if self.magnitude == "M7":
            feedback = -0.1 * self.eta0 * u * (g * p["read"]).unsqueeze(1)
            change = change + feedback
        retained = state["W"] * (
            lam if isinstance(lam, float) or isinstance(lam, int) else lam[:, None]
        )
        # Unit-rate bounded_write on the clipped signed increment is identical
        # to the original update when |rate * activity| <= 1.
        w = bounded_write(retained, torch.ones_like(g), change.clamp(-1, 1))
        r = (w * key.unsqueeze(-1)).sum(1)
        forecast = (dist + 0.1 * (base + gain * r)).clamp(0, 1)
        pending = dict(key=key, dist=dist, forecast=forecast, read=r, tick=i)
        if active is not None:
            pending["active"] = active
        new = dict(
            W=w,
            pending=pending,
            visit=visit,
            count=state["count"] + (g > 0),
            tick=i + 1,
        )
        info = {}
        if trace:
            info = dict(
                g=g,
                e=e,
                eta=eta,
                lam=torch.full_like(g, lam) if not torch.is_tensor(lam) else lam,
                value=value,
                feedback=feedback,
            )
            if trace is True:
                prob = key.square()
                info.update(
                    norm=w.norm(dim=(1, 2)),
                    rank=effective_rank(w),
                    key_entropy=-(prob * prob.clamp_min(1e-12).log()).sum(-1),
                )
        return r, new, info
