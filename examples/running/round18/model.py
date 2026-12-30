"""Same frozen E0 and fitted 9-vector as round16.Residual, replacing only delta."""

import torch

from ..round16.model import Residual
from .rules import EnvMemory

GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
CAPS = (0.1, 0.3, 0.6)
ARMS = (
    "R0",
    "T0",
    "T2",
    "T2_50",
    "T2_90",
    "T5",
    "T7",
    "T7_5",
    "D0",
    "D0_pure",
    "D2",
    "D5",
    "D8",
    "M3",
    "M6",
    "M7",
    "C_abc",
    *(f"M0_{x:g}" for x in GRID),
    *(f"M4_{x:g}" for x in CAPS),
)
CANDIDATES = tuple(
    a
    for a in ARMS
    if a not in ("T2_50", "T2_90", "T7_5", "D0_pure", "D5", "M6", "C_abc")
)


def config(arm, quantiles):
    if arm not in ARMS:
        raise ValueError(arm)
    kind, _, v = arm.partition("_")
    if kind.startswith("T"):
        return dict(
            timing=kind,
            delta=quantiles[v if kind == "T2" and v else "75"],
            lam=(2 ** (-1 / 5) if v else 1.0) if kind == "T7" else 2 ** (-1 / 15),
        )
    if kind.startswith("D"):
        return dict(direction=kind, pure=v == "pure")
    if kind.startswith("M"):
        return dict(
            magnitude=kind,
            eta0=float(v) if kind == "M0" else 0.1,
            cap=float(v) if kind == "M4" else 0.3,
        )
    return dict(abc=arm == "C_abc")


class Predictor(Residual):
    def __init__(self, arm, quantiles):
        super().__init__("E2")
        del self.key, self.gates, self.bias
        self.memory = EnvMemory(**config(arm, quantiles))

    def delta(self, d, base, state, mode="on"):
        raw = d["raw"]
        keys = self.memory.keys(raw[..., :16])
        result = []
        for i, row in enumerate(raw.unbind()):
            r, state, _ = self.memory(
                row[:, :16],
                row,
                state,
                key=keys[i],
                dist=d["dist"][i],
                base=base[i, ..., 0],
                gain=self.gain[0],
                trace=False,
            )
            result.append(r)
        return torch.stack(result), state
