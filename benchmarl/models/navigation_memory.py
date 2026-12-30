"""Local, causal plastic navigation policies for the controlled HAN ablations.

No simulator labels enter the policy. All persistent tensors belong to individual
agents, including the deterministic sensor/command history used by static controls.
"""

import math

import torch
from torch import nn

LEGACY_TRIALS = ("L10", "L01", "L11", "L12", "L13", "L14")
MEMORY_TRIALS = (
    "P0",
    "P1",
    "P2",
    "P3",
    *(f"G{i:03b}" for i in range(8)),
    "Jself",
    "Jraw",
    "M001",
    "M101",
    "M010",
    "M011",
    "M110",
    "M111",
    "K-static",
    "K-GRU",
)
MIXED_TRIALS = ("M001", "M101", "M011", "M111", "K-static", "K-GRU")
# Error deadband, full-scale novelty and scale for the signed post activity.
ENV_SCALE = (0.005, 0.04, 0.04)
DYN_SCALE = (0.001, 0.03, 0.03)


def memories(kind):
    if kind.startswith(("G", "J")) or kind == "M101":
        return "E"
    if kind in ("M010", "M011"):
        return "D"
    return "ED" if kind in ("M110", "M111") else ""


def memory_shapes(kind):
    shapes = {"history": (19,)} if kind not in ("P0", "P1") else {"history": (1,)}
    for key in memories(kind):
        shapes[key] = (16, 8) if key == "E" else (8, 2)
        shapes["count" + key] = (shapes[key][1],)
    if kind == "K-GRU":
        shapes["gru"] = (matched_size(kind),)
    return shapes


def sector_change(previous, current, displacement, directions, compensate=True):
    """Reproject visible endpoints into the current scan, resolving occlusions by range."""
    if compensate:
        points = (1 - previous).unsqueeze(-1) * directions - displacement.unsqueeze(-2)
        length = points.norm(dim=-1)
        index = (torch.atan2(points[..., 1], points[..., 0]) * (16 / math.pi)).round()
        index = index.long().remainder(32)
        values = torch.where(previous > 0, (1 - length).clamp_min(0), 0.0)
        expected = torch.zeros_like(values).scatter_reduce_(-1, index, values, "amax")
    else:
        expected = previous
    valid = (expected > 0) & (current > 0)
    count = valid.unflatten(-1, (8, 4)).sum(-1)
    diff = ((current - expected) * valid).unflatten(-1, (8, 4)).sum(-1)
    return diff / count.clamp_min(1), count / 4


def bounded_write(retained, rate, activity):
    return retained + rate.unsqueeze(-2) * (activity - activity.abs() * retained)


def query(memory, key):
    key = key / key.abs().sum(-1, keepdim=True).clamp_min(1)
    return (key.unsqueeze(-1) * memory).sum(-2)


def motion_key(velocity, command, older):
    return torch.cat(
        (
            torch.ones_like(command[..., :1]),
            velocity,
            command,
            (older - command) * 0.5,
            command.norm(dim=-1, keepdim=True) / math.sqrt(2),
        ),
        -1,
    )


class Association(nn.Module):
    """Shared modulators with individual, directional states. Read before write."""

    def __init__(self, key, switches, self_feedback=False):
        super().__init__()
        self.motion = key == "D"
        self.key = key
        self.half, self.max_eta, self.horizon = (
            (40, 0.2, 8) if self.motion else (15, 0.5, 4)
        )
        rows, cols = (8, 2) if self.motion else (16, 8)
        self.A = nn.Parameter(torch.empty(rows, cols).uniform_(0.95, 1.05))
        self.B = nn.Parameter(torch.zeros(cols))
        self.C = nn.Parameter(torch.zeros(cols))
        self.feedback = nn.Linear(rows, cols, bias=False) if self_feedback else None
        adapt_write, adapt_forget, adapt_read = (bit == "1" for bit in switches)
        self.adapt_forget = adapt_forget
        self.confidence = nn.Linear(4, 1) if "1" in switches else None
        self.write_gate = nn.Linear(5, 1) if adapt_write else None
        self.read_gate = nn.Linear(22, 1) if adapt_read else None
        for layer in (self.write_gate, self.read_gate):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if self.confidence is not None:
            with torch.no_grad():
                # Match quality, temporal agreement, nearby returns and innovation.
                self.confidence.weight.copy_(
                    torch.tensor([[1.0, 2.0, -2.0 if self.motion else 0.0, 0.0]])
                )
                self.confidence.bias.fill_(-0.5)

    def forward(
        self,
        x,
        old,
        count,
        key,
        read_key,
        q,
        prior,
        novelty,
        quality,
        risk,
        valid,
        verifiable,
        controls,
        trace,
    ):
        b = self.key
        if controls.get("clear" + b, False):
            old, count = torch.zeros_like(old), torch.zeros_like(count)
        # Gate decisions use only the pre-decay memory. Missing evidence cannot
        # count as a confirmation of recovery.
        past = query(old, read_key)
        if self.motion:
            conflict = -nn.functional.cosine_similarity(
                past, q, dim=-1, eps=1e-5
            ).unsqueeze(-1)
            conflict = conflict.expand_as(q)
        else:
            conflict = -(past * q) / ((past * q).abs() + 1e-5)
        agreement = (1 - (prior - q).abs() * 0.5).clamp(0, 1)
        reliability = torch.stack((quality, agreement, risk, novelty), -1)
        c = (
            self.confidence(reliability).squeeze(-1).sigmoid()
            if self.confidence is not None
            else quality
        )
        c = c * valid
        # Use "quiet" only on reliable, informative samples.
        count = torch.where(
            valid & verifiable & (novelty == 0) & (c >= 0.5),
            (count + 1).clamp_max(self.horizon),
            0.0,
        )
        z = torch.maximum(conflict.clamp(0, 1) * novelty, count / self.horizon)
        features = torch.stack((novelty, c, z, old.norm(dim=-2), risk), -1)
        rate = (
            self.max_eta * 0.5 * valid
            if self.write_gate is None
            else (
                self.max_eta
                * c
                * novelty
                * self.write_gate(features).squeeze(-1).sigmoid()
            )
        )
        keep = torch.full_like(q, 2 ** (-1 / self.half))
        if self.adapt_forget:
            keep = keep * (1 - c * z)
        if "f" + b in controls:
            keep = (1 - controls["f" + b]).expand_as(keep)
        if "eta" + b in controls:
            rate = controls["eta" + b].expand_as(rate) * valid
        if controls.get("freeze" + b, False):
            rate = torch.zeros_like(rate)
        retained = keep.unsqueeze(-2) * old
        read = query(retained, read_key)
        if self.read_gate is None:
            gate = torch.ones_like(q)
        else:
            # Split linear projection to avoid replicating x across all sectors.
            coef = self.read_gate.weight[0]
            gate = (
                nn.functional.linear(x, coef[:16].unsqueeze(0), self.read_gate.bias)
                + coef[16] * read
                + (features * coef[17:]).sum(-1)
            ).sigmoid()
        if "r" + b in controls:
            gate = controls["r" + b].expand_as(read)
        if self.feedback is not None:
            q = (self.feedback(key) + (key.unsqueeze(-1) * old).sum(-2)).tanh()
        p = key.unsqueeze(-1)
        terms = self.A * p * q.unsqueeze(-2)
        linear = self.B * p + (self.C * q).unsqueeze(-2)
        if self.motion:
            # Constant key captures sustained wind only through a measured error.
            linear = torch.cat(
                (torch.zeros_like(linear[..., :1, :]), linear[..., 1:, :]), -2
            )
        if "window_inputs" in controls:
            # Optional differentiable inputs for the four-step window policy.
            controls["window_inputs"].update(raw=terms + linear, rate=rate)
        activity = (terms + linear).tanh()
        new = bounded_write(retained, rate, activity)
        if trace is not None:
            trace.update(
                {
                    k + b: v.detach()
                    for k, v in dict(
                        n=novelty,
                        c=c,
                        z=z,
                        eta=rate,
                        f=1 - keep,
                        r=gate,
                        norm=new.norm(dim=-2),
                        change=(new - old).norm(dim=-2),
                        effective=keep * (1 - rate * activity.abs().mean(-2)),
                        saturation=(new.abs() >= 0.99).float().mean(-2),
                    ).items()
                }
            )
        return new, count, gate * read


def matched_size(kind):
    # Reference M111 includes both ABC rules, their gates, and a bias-free
    # two-output readout (all other layers identical).
    extra = 164 + 2 * (5 + 6 + 23) + 20
    if kind == "K-static":
        return min(range(1, 129), key=lambda n: abs(18 * (n - 16) - extra))
    return min(range(1, 65), key=lambda n: abs(3 * n * (16 + n + 2) + 2 * n - extra))


class MemoryPolicy(nn.Module):
    """32 rays / 3 frames. State never contains labels or simulator-only events."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.motion_features = kind not in ("P0", "P1")
        self.compensate = kind not in ("P2", "Jraw")
        theta = torch.arange(32) * math.pi / 16
        self.register_buffer("directions", torch.stack((theta.cos(), theta.sin()), -1))
        self.scan = nn.Sequential(
            nn.Conv1d(3, 4, 5, padding=2, padding_mode="circular"),
            nn.ELU(),
            nn.Conv1d(4, 2, 3, padding=1, padding_mode="circular"),
            nn.ELU(),
        )
        # 7 kinematic features, 10 signed changes, 8 quality values, 4 lagged
        # commands and a history flag. Same input slots for the static controls.
        self.fuse = nn.Linear(64 + 30, 16)
        self.head = nn.Linear(16, 4)
        units = matched_size(kind) if kind == "K-static" else 16
        self.static = nn.Sequential(
            nn.Linear(16, units, bias=False), nn.Tanh(), nn.Linear(units, 2, bias=False)
        )
        nn.init.zeros_(self.static[-1].weight)
        self.banks = nn.ModuleDict()
        switches = (
            kind[1:] if kind.startswith("G") else ("000" if kind == "Jself" else "111")
        )
        # Reserve identical initial weights for shared components in all arms.
        with torch.random.fork_rng(devices=[]):
            for b in memories(kind):
                with torch.random.fork_rng(devices=[]):
                    self.banks[b] = Association(b, switches, kind == "Jself")
            if self.banks:
                self.out = nn.Linear(
                    sum(8 if b == "E" else 2 for b in self.banks), 2, bias=False
                )
            if kind == "K-GRU":
                units = matched_size(kind)
                self.cell = nn.GRUCell(16, units)
                self.out = nn.Linear(units, 2, bias=False)

    def features(self, obs, history, reset):
        v, g, u = obs[..., :2], obs[..., 2:4], obs[..., 4:6]
        distance = g.norm(dim=-1, keepdim=True)
        active = (distance >= 0.1) & (distance < 10)
        scans = obs[..., 6:].unflatten(-1, (3, 32))
        goal = (
            torch.cat((g, torch.zeros_like(distance)), -1)
            if self.kind == "P0"
            else torch.cat(
                (g / distance.clamp_min(1e-6), distance / (1 + distance)), -1
            )
        )
        encoded = self.scan(scans.reshape(-1, 3, 32)).reshape(*obs.shape[:-1], 64)
        kin = torch.cat((v, goal, u), -1)
        if not self.motion_features:
            extra = obs.new_zeros(*obs.shape[:-1], 23)
            return (
                self.fuse(torch.cat((encoded, kin, extra), -1)).tanh(),
                torch.zeros_like(history),
                {},
                active,
            )
        # History holds previous goal vector, velocity, two commands, previous
        # innovations and age. Repeated reset scans carry no motion evidence.
        old = torch.where(reset, 0.0, history)
        prev_g, prev_v, u2, u3, prior_e, prior_d, age = old.split(
            [2, 2, 2, 2, 8, 2, 1], -1
        )
        ready = (age > 0) & active
        err_e, quality = sector_change(
            scans[..., -2, :],
            scans[..., -1, :],
            prev_g - g,
            self.directions,
            self.compensate,
        )
        err_e = err_e * ready
        quality = quality * ready
        err_d = (v - 0.75 * prev_v - 0.1 * u) * ready
        q_e = (err_e / ENV_SCALE[2]).tanh()
        q_d = (err_d / DYN_SCALE[2]).tanh()
        hist = torch.cat((g, v, u, u2, q_e, q_d, (age + 1).clamp_max(3)), -1) * active
        extra = torch.cat((q_e, q_d, quality, u2, u3, ready), -1)
        x = self.fuse(torch.cat((encoded, kin, extra), -1)).tanh()
        features = {}
        if self.banks:
            risk = scans[..., -1, :].unflatten(-1, (8, 4)).amax(-1)
            if "E" in self.banks:
                lo, hi, _ = ENV_SCALE
                novelty = ((err_e.abs() - lo) / (hi - lo)).clamp(0, 1)
                features["E"] = (
                    x,
                    x,
                    q_e,
                    prior_e,
                    novelty,
                    quality,
                    risk,
                    quality > 0,
                    quality > 0,
                )
            if "D" in self.banks:
                lo, hi, _ = DYN_SCALE
                novelty = (
                    ((err_d.norm(dim=-1, keepdim=True) - lo) / (hi - lo))
                    .clamp(0, 1)
                    .expand_as(q_d)
                )
                # No fictitious delay evidence before three commands exist.
                key = motion_key(prev_v, u, torch.where(age >= 3, u3, u))
                risk_d = risk.amax(-1, keepdim=True).expand_as(q_d)
                quality_d = (1 - (prior_d - q_d).abs() * 0.5).clamp(0, 1)
                features["D"] = (
                    key,
                    (v, u2),
                    q_d,
                    prior_d,
                    novelty,
                    quality_d,
                    risk_d,
                    ready.expand_as(q_d),
                    u.abs() > 0.05,
                )
        return x, hist, features, active

    def forward(self, obs, state, reset, controls=None, trace=None):
        x, hist, features, active = self.features(obs, state["history"], reset)
        result = {"history": hist}
        logits = self.head(x)
        base = logits[..., :2] + self.static(x)
        delta = torch.zeros_like(base)
        if self.banks:
            reads = []
            for b, bank in self.banks.items():
                key, query_key, *data = features[b]
                if b == "D":
                    velocity, older = query_key
                    query_key = motion_key(velocity, base.tanh(), older)
                old = torch.where((reset | ~active).unsqueeze(-1), 0.0, state[b])
                count = torch.where(reset | ~active, 0.0, state["count" + b])
                new, count, read = bank(
                    x, old, count, key, query_key, *data, controls or {}, trace
                )
                reads.append(read)
                result[b] = new
                result["count" + b] = count
            delta = 0.5 * self.out(torch.cat(reads, -1)).tanh()
        elif self.kind == "K-GRU":
            h = torch.where(reset | ~active, 0.0, state["gru"])
            h = self.cell(x.flatten(0, -2), h.flatten(0, -2)).reshape_as(h) * active
            result["gru"] = h
            delta = 0.5 * self.out(h).tanh()
        if trace is not None:
            trace["correction"] = delta.detach()
            trace["base"] = base.detach()
        return torch.cat((base + delta, logits[..., 2:]), -1), result
