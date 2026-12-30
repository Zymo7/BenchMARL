"""Lag3 variant with nonoverlapping four-step ABCD commits."""

import torch
from torch import nn
from benchmarl.models.avoidance import Avoidance
from benchmarl.models.navigation_memory import bounded_write


class WindowPolicy(Avoidance):
    def __init__(self, branch="Lag3D4"):
        assert branch == "Lag3D4"
        super().__init__("Lag3")
        self.branch = branch
        bank = self.banks["E"]
        bank.D = nn.Parameter(torch.zeros_like(bank.A))
        self.shapes.update(phase=(1,), total=(16, 8), rates=(8,))
        self.mass = sum(2 ** (-j / bank.half) for j in range(4))

    def residual(self, state, inputs, trace=None, intervention=None):
        x, active, reset, age, g, *data = inputs
        keep = active & ~reset
        old = state["E"] * keep.unsqueeze(-1)
        lag = state["lag"] * keep.unsqueeze(-1)
        key = torch.where(age >= 3, lag[..., 0, :], x)
        state["lag"] = torch.cat(
            (lag[..., 1:, :], x.unsqueeze(-2)), -2
        ) * active.unsqueeze(-1)
        bank = self.banks["E"]
        parts = {}
        _, count, z = bank(
            x,
            old,
            state["countE"] * keep,
            key,
            x,
            *data,
            {"window_inputs": parts},
            trace,
        )
        phase = state["phase"] * keep
        due = phase == 3
        total = state["total"] * keep.unsqueeze(-1) + parts["raw"]
        rates = state["rates"] * keep + parts["rate"]
        # Average pre/post terms and their association before applying tanh.
        # Match the linearized four-step write mass and the exact half-life.
        activity = (total * 0.25 + bank.D).tanh()
        rate = (self.mass * 0.25 * rates).clamp_max(1.0)
        candidate = bounded_write(0.5 * old, rate, activity)
        state["E"] = torch.where(due.unsqueeze(-1), candidate, old)
        state["countE"] = count
        state["phase"] = (phase + 1) * (~due & active)
        state["total"] = total * (~due & active).unsqueeze(-1)
        state["rates"] = rates * (~due & active)
        if trace is not None:
            trace.update(
                etaE=(rate * due).detach(),
                changeE=(state["E"] - old).detach().norm(dim=-2),
                normE=state["E"].detach().norm(dim=-2),
                fE=(0.5 * due).expand_as(rate),
            )
            trace.pop("effectiveE", None)
            trace.pop("saturationE", None)
        correction = 0.5 * self.out(z * g).tanh() * active
        if intervention is not None:
            assert set(intervention) == {"off"}
            correction = correction * (~intervention["off"])
        return correction
