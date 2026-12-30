"""Residual policies for the four-layout navigation study.

All branches accept the same local observations as P3. The history is purely
deterministic, so PPO can batch its feature extraction across time. Only the
learned recurrent part needs a differentiable 32-step rollout.
"""

import torch
from torch import nn

from .navigation_memory import Association, MemoryPolicy, query


def risk_gate(obs, age):
    """Relative closing speed, including ego motion. Zero return means no echo."""
    echoes = obs[..., 6:].unflatten(-1, (3, 8, 4)).amax(-1)
    valid = (echoes > 0).all(-2) & (age >= 2)
    speed = ((echoes[..., 2, :] - echoes[..., 0, :]) / 0.2).clamp(0, 1.2) * valid
    current = echoes[..., 2, :]
    gap = 1 - current - 0.1
    return (((0.2 - gap + 0.5 * speed) / 0.15).clamp(0, 1) * (current > 0)).amax(
        -1, keepdim=True
    )


class Avoidance(MemoryPolicy):
    def __init__(self, branch="P3"):
        super().__init__("P3")
        self.branch = branch
        self.shapes = {"history": (19,)}
        self.lag = branch == "Lag3"
        self.use_gate = branch.endswith("1") or self.lag
        if branch == "P3":
            return
        if branch != "Joint":
            self.requires_grad_(False)
        if branch in ("FF0", "FF1"):
            self.ff = nn.Sequential(nn.Linear(16, 11, bias=False), nn.Tanh())
            dim = 11
        elif branch in ("GRU0", "GRU1"):
            self.cell = nn.GRUCell(16, 3)
            self.shapes["gru"] = (3,)
            dim = 3
        else:
            label = {"Joint": "HA0", "Lag3": "HC1"}.get(branch, branch)
            if label not in ("HA0", "HA1", "HB0", "HB1", "HC0", "HC1"):
                raise ValueError(branch)
            bank = Association("E", "111" if label[1] == "A" else "101")
            bank.half = 4 if label[1] == "C" else 15
            self.banks["E"] = bank
            self.shapes.update(E=(16, 8), countE=(8,))
            if self.lag:
                self.shapes["lag"] = (3, 16)
            dim = 8
        self.out = nn.Linear(dim, 2, bias=False)
        nn.init.zeros_(self.out.weight)

    def initial(self, n):
        return {
            k: self.directions.new_zeros(n, 4, *shape)
            for k, shape in self.shapes.items()
        }

    def encode(self, obs, hist, reset):
        x, new, feat, active = self.features(obs, hist, reset)
        logits = self.head(x)
        base = torch.cat((logits[..., :2] + self.static(x), logits[..., 2:]), -1)
        age = torch.where(reset, 0.0, hist[..., -1:])
        g = risk_gate(obs, age)
        args = feat["E"][2:] if self.banks else ()
        return base, new, (x, active, reset, age, g, *args)

    def residual(self, state, inputs, trace=None, intervention=None):
        x, active, reset, age, g, *data = inputs
        keep = active & ~reset
        if self.banks:
            old = state["E"] * keep.unsqueeze(-1)
            count = state["countE"] * keep
            key = x
            if self.lag:
                lag = state["lag"] * keep.unsqueeze(-1)
                key = torch.where(age >= 3, lag[..., 0, :], x)
                state["lag"] = torch.cat(
                    (lag[..., 1:, :], x.unsqueeze(-2)), -2
                ) * active.unsqueeze(-1)
            if intervention is not None:
                clear = intervention["clear"]
                old = old * (~clear).unsqueeze(-1)
                count = count * (~clear)
            bank = self.banks["E"]
            old_trace = {} if intervention is not None and trace is None else trace
            new, count, z = bank(x, old, count, key, x, *data, {}, old_trace)
            if intervention is not None:
                retained = old * (1 - old_trace["fE"]).unsqueeze(-2)
                new = torch.where(intervention["freeze"].unsqueeze(-1), retained, new)
                shuffled = old_trace["rE"] * query(retained.roll(7, -2), x)
                z = torch.where(intervention["shuffle"], shuffled, z)
            state["E"] = new
            state["countE"] = count
        elif hasattr(self, "ff"):
            z = self.ff(x)
        else:
            z = (
                self.cell(
                    x.flatten(0, -2), (state["gru"] * keep).flatten(0, -2)
                ).reshape(*x.shape[:-1], 3)
                * active
            )
            state["gru"] = z
        if self.use_gate:
            z = z * g
        correction = 0.5 * self.out(z).tanh() * active
        if intervention is not None:
            correction = correction * (~intervention["off"])
        return correction

    def step(self, obs, state, reset, trace=None, intervention=None):
        base, h, inputs = self.encode(obs, state["history"], reset)
        state = {**state, "history": h}
        if trace is not None:
            trace.update(g=inputs[4], base=base[..., :2])
        if self.branch == "P3":
            return base, state
        delta = self.residual(state, inputs, trace, intervention)
        if trace is not None:
            trace["correction"] = delta
        return torch.cat((base[..., :2] + delta, base[..., 2:]), -1), state

    def sequence(self, obs, hist, reset, state):
        base, _, inputs = self.encode(obs, hist, reset)
        if self.branch == "P3":
            return base
        # state is the detached memory at the beginning of this set of sequences.
        carry = dict(state)
        changes = [self.residual(carry, t) for t in zip(*(v.unbind(0) for v in inputs))]
        return torch.cat((base[..., :2] + torch.stack(changes), base[..., 2:]), -1)
