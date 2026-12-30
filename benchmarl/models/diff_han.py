"""Functional Hebbian actor for recurrent PPO for navigation."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torchrl.data import Composite, Unbounded

from .common import Model, ModelConfig


def _state_shapes(hidden, input_size, interaction=False, gate_context="none"):
    shapes = {"phase": (1,)}
    if gate_context in ("change", "prediction", "auxiliary", "weight_change"):
        shapes["previous"] = (hidden,)
    if gate_context == "feedback":
        shapes["velocity"] = (2,)
    sizes = (
        ((hidden, hidden // 2),) if interaction else ((input_size, hidden), (hidden, 4))
    )
    for i, (inputs, outputs) in enumerate(sizes):
        shapes.update(
            {
                f"weight{i}": (inputs, outputs),
                f"pairs{i}": (inputs, outputs),
                f"pre{i}": (inputs,),
                f"post{i}": (outputs,),
            }
        )
    return shapes


class PlasticLayer(nn.Module):
    bounded = False
    squash_activity = False

    def __init__(self, inputs, outputs, d_scale, device):
        super().__init__()
        weight = torch.randn(inputs, outputs, device=device)
        self.register_buffer("initial", weight * (0.1 / weight.abs().max()))
        for name in "ABC":
            setattr(self, name, nn.Parameter(torch.zeros_like(weight)))
        self.D = nn.Parameter(torch.zeros_like(weight)) if d_scale else None
        self.d_scale = d_scale

    @staticmethod
    def activation_stat(x):
        x = x.tanh()
        rms = torch.linalg.vector_norm(x, dim=-1, keepdim=True) / x.shape[-1] ** 0.5
        return x / rms.clamp_min(1e-8)

    def activity_terms(self, pairs, pre, post):
        return self.A * pairs, self.B * pre.unsqueeze(-1), self.C * post.unsqueeze(-2)

    def updated(self, weight, pairs, pre, post, residual=False, write=1.0):
        a, b, c = self.activity_terms(pairs, pre, post)
        delta = a + b + c
        if self.D is not None:
            delta = delta + self.d_scale * self.D
        if self.squash_activity:
            delta = delta.tanh()
        if self.bounded:
            return weight + 0.01 * write * (delta - delta.abs() * weight)
        candidate = weight + 0.01 * delta * write
        norm = torch.linalg.matrix_norm(candidate, ord=2, keepdim=True)
        return candidate / norm.clamp_min(1.0 if residual else 1e-8)


class GlobalRetention(nn.Module):
    """Same learnable logit for every agent and observation."""

    def __init__(self, device):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(1, device=device))

    def forward(self, x):
        return self.logit.expand(*x.shape[:-1], 1)


class DifferentiableHan(Model):
    write_each_step = False

    def __init__(
        self,
        hidden_size,
        d_scale,
        input_size=9,
        base_mode="legacy",
        retention=1.0,
        adaptive_retention=False,
        gate_context="none",
        global_retention=False,
        disable_plasticity=False,
        static_width=0,
        navigation_input=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not 0 <= retention <= 1 or (retention != 1 and base_mode != "interaction"):
            raise ValueError(
                "Fixed retention must be in [0,1] and requires interaction HAN"
            )
        if gate_context not in (
            "none",
            "weight",
            "change",
            "prediction",
            "channels",
            "auxiliary",
            "weight_change",
            "feedback",
        ) or (gate_context != "none" and not adaptive_retention):
            raise ValueError("Extra gate context requires adaptive retention")
        self.gate_context = gate_context
        self.retention = retention
        if (
            (self.n_agents != 1 and base_mode != "interaction")
            or not self.input_has_agent_dim
            or self.centralised
            or not self.share_params
            or self.input_leaf_spec.shape[-1] != input_size
            or self.output_leaf_spec.shape[-1] != 4
        ):
            raise ValueError(
                f"diff_han requires shared decentralised {input_size}-input, 4-output navigation"
            )
        self.observation_key = self.in_key
        interaction = base_mode == "interaction"
        if interaction:
            if navigation_input:
                if input_size < 7 or hidden_size < 4 or hidden_size % 2 or not d_scale:
                    raise ValueError(
                        "Expected kinematics and scan, even width and nonzero d_scale"
                    )
            elif input_size not in (36, 38, 40) or hidden_size != 16 or not d_scale:
                raise ValueError(
                    "Interaction HAN requires 36, 38 or 40 inputs, 16 features and nonzero d_scale"
                )
            self.encoder = nn.Linear(input_size, hidden_size, device=self.device)
            self.action_head = nn.Linear(hidden_size, 4, device=self.device)
            self.correction = nn.Linear(
                hidden_size // 2, 2, bias=False, device=self.device
            )
        self.layers = nn.ModuleList(
            [PlasticLayer(hidden_size, hidden_size // 2, d_scale, self.device)]
            if interaction
            else [
                PlasticLayer(input_size, hidden_size, d_scale, self.device),
                PlasticLayer(hidden_size, 4, d_scale, self.device),
            ]
        )
        if base_mode not in ("legacy", "static", "residual", "interaction"):
            raise ValueError(f"Unknown HAN base mode: {base_mode}")
        self.base_mode = base_mode
        if base_mode != "legacy":
            for layer in self.layers:
                layer.base = nn.Parameter(layer.initial.clone())
        if global_retention or disable_plasticity:
            if (
                not interaction
                or adaptive_retention
                or retention != 1
                or (global_retention and disable_plasticity)
            ):
                raise ValueError("Choose one interaction HAN memory mode")
        if static_width and (not disable_plasticity or static_width < 0):
            raise ValueError("Static correction requires disabled plasticity")
        self.static_correction = None
        if static_width:
            # Replace the memory budget by a trainable observation-only correction.
            # Start at the same logits and preserve RNG state for the critic.
            with torch.random.fork_rng(devices=[]):
                self.static_correction = nn.Sequential(
                    nn.Linear(hidden_size, static_width, bias=False, device="cpu"),
                    nn.Tanh(),
                    nn.Linear(static_width, 2, bias=False, device="cpu"),
                )
                nn.init.zeros_(self.static_correction[-1].weight)
                self.static_correction.to(self.device)
        self.disable_plasticity = disable_plasticity
        if disable_plasticity:
            # Initialize all branches first to keep the critic RNG stream matched.
            del self.correction
            self.layers = nn.ModuleList()
        self.retention_gate = GlobalRetention(self.device) if global_retention else None
        if adaptive_retention:
            if not interaction or retention != 1.0:
                raise ValueError(
                    "Adaptive retention requires interaction HAN without fixed decay"
                )
            # Preserve initialization of the critic and RNG stream for matched runs.
            with torch.random.fork_rng(devices=[]):
                gate = nn.Linear(
                    {
                        "none": hidden_size,
                        "prediction": 3 * hidden_size,
                        "weight_change": 3 * hidden_size,
                        "feedback": 2 * hidden_size + 2,
                    }.get(gate_context, 2 * hidden_size),
                    1,
                    device="cpu",
                )
                if gate_context == "feedback":
                    if not navigation_input:
                        raise ValueError(
                            "Feedback requires the navigation observation layout"
                        )
                    self.write_gate = nn.Linear(
                        2 * hidden_size + 2, 1, device=self.device
                    )
                    nn.init.zeros_(self.write_gate.weight)
                    nn.init.zeros_(self.write_gate.bias)
                if gate_context in ("prediction", "auxiliary"):
                    # Shared residual dynamics for each encoded feature.
                    self.predictor = nn.Linear(4, 1, device="cpu")
                    nn.init.zeros_(self.predictor.weight)
                    nn.init.zeros_(self.predictor.bias)
                    self.predictor.to(self.device)
                elif gate_context == "channels":
                    self.row_bias = nn.Parameter(
                        torch.zeros(hidden_size, device=self.device)
                    )
                    self.local_gain = nn.Parameter(torch.zeros(2, device=self.device))
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
            self.retention_gate = gate.to(self.device)
        self.shapes = _state_shapes(hidden_size, input_size, interaction, gate_context)
        self.keys_by_name = {
            name: (self.agent_group, f"han_{name}_{self.model_index}")
            for name in self.shapes
        }
        self.in_keys += ["is_init", *self.keys_by_name.values()]

    def retention_value(self, x, weight, previous=None):
        """Use only information available before the current plastic write."""
        if self.gate_context in (
            "weight",
            "prediction",
            "channels",
            "auxiliary",
            "weight_change",
            "feedback",
        ):
            magnitude = torch.linalg.vector_norm(weight, dim=-1)
            inputs = torch.cat((x, magnitude), -1)
            if self.gate_context in ("prediction", "weight_change"):
                inputs = torch.cat((inputs, (x - previous).abs()), -1)
            if self.gate_context == "feedback":
                inputs = torch.cat((inputs, previous), -1)
            logit = self.retention_gate(inputs)
            if self.gate_context == "channels":
                logit = (
                    logit
                    + self.row_bias
                    + self.local_gain[0] * x
                    + self.local_gain[1] * magnitude
                )
        else:
            if self.gate_context == "change":
                x = torch.cat((x, (x - previous).abs()), -1)
            logit = self.retention_gate(x)
        return 0.8 + 0.2 * logit.sigmoid()

    def predict_features(self, x, weight, logits):
        # Conditional mean action proxy is available before sampling the action.
        command = logits[..., :2].tanh().unsqueeze(-2).expand(*x.shape, 2)
        features = torch.cat(
            (x.unsqueeze(-1), weight.norm(dim=-1, keepdim=True), command), -1
        )
        # F5 trains the shared encoder via the residual path only.
        source = x if self.gate_context == "auxiliary" else x.detach()
        return source + self.predictor(features.detach()).squeeze(-1)

    def step(
        self, x, state, reset, freeze=False, retention=None, valid=None, write=None
    ):
        """Emit logits before committing the update. All leading axes stay independent."""
        # The original M=10 deque is cleared every four steps. Running sums
        # are sufficient for that window, including across collector boundaries.
        phase = torch.where(reset, 0, state["phase"])
        due = ((phase == 3) | self.write_each_step) & ~torch.as_tensor(
            freeze, device=x.device
        )
        next_state = {"phase": (phase + 1) % 4}
        if self.base_mode == "interaction":
            if self.gate_context == "feedback":
                # VMAS nominal free motion (dt=.1, unit mass, drag=.25).
                # Contacts and external disturbances both yield innovations.
                expected = 0.75 * state["velocity"] + 0.1 * x[..., 4:6]
                feedback = torch.where(reset, 0.0, 10 * (x[..., :2] - expected))
                next_state["velocity"] = x[..., :2]
            x = self.encoder(x).tanh()
            base = self.action_head(x)
            if self.gate_context in ("change", "weight_change"):
                next_state["previous"] = x
            if self.disable_plasticity:
                if self.static_correction is not None:
                    base = torch.cat(
                        (base[..., :2] + self.static_correction(x), base[..., 2:]), -1
                    )
                return base, {k: torch.zeros_like(v) for k, v in state.items()}
        for i, layer in enumerate(self.layers):
            legacy = self.base_mode == "legacy"
            weight = torch.where(
                reset.unsqueeze(-1), layer.initial if legacy else 0, state[f"weight{i}"]
            )
            effective = weight if legacy else layer.base + weight
            y = (x.unsqueeze(-2) @ effective).squeeze(-2)
            if self.base_mode == "static":
                next_state[f"weight{i}"] = weight
                for term in ("pairs", "pre", "post"):
                    key = f"{term}{i}"
                    next_state[key] = torch.zeros_like(state[key])
                x = y.tanh() if i == 0 else y
                continue
            p, q = layer.activation_stat(x), layer.activation_stat(y)
            sums = []
            for name, value in (
                ("pairs", p.unsqueeze(-1) * q.unsqueeze(-2)),
                ("pre", p),
                ("post", q),
            ):
                key = f"{name}{i}"
                matrix = name == "pairs"
                if self.write_each_step:
                    sums.append(value)
                    next_state[key] = torch.zeros_like(value)
                    continue
                total = (
                    torch.where(reset.unsqueeze(-1) if matrix else reset, 0, state[key])
                    + value
                )
                next_state[key] = torch.where(
                    (phase == 3).unsqueeze(-1) if matrix else phase == 3, 0, total
                )
                sums.append(total / 4)
            if due.any():
                # Decay only the old fast matrix, once per committed write.
                if self.retention_gate is not None and retention is None:
                    prior = (
                        feedback
                        if self.gate_context == "feedback"
                        else state.get("previous")
                    )
                    if (
                        self.gate_context in ("prediction", "weight_change")
                        and valid is not None
                    ):
                        prior = torch.where(valid, prior, x)
                    retention = self.retention_value(x, weight, prior)
                if self.write_each_step:
                    # Match four-step decay and total writing for constant inputs.
                    retention = retention.sqrt().sqrt()
                previous = weight * (
                    self.retention if retention is None else retention.unsqueeze(-1)
                )
                if self.gate_context == "feedback" and write is None:
                    features = torch.cat((x, weight.norm(dim=-1), feedback), -1)
                    write = 2 * self.write_gate(features).sigmoid().unsqueeze(-1)
                if self.write_each_step:
                    write = write / (
                        (1 + retention) * (1 + retention.square())
                    ).unsqueeze(-1)
                updated = layer.updated(
                    previous,
                    *sums,
                    residual=not legacy,
                    write=1.0 if write is None else write,
                )
                weight = torch.where(due.unsqueeze(-1), updated, weight)
            next_state[f"weight{i}"] = weight
            if self.base_mode == "interaction":
                reference = (x.unsqueeze(-2) @ layer.base).squeeze(-2)
                delta = self.correction(y.tanh() - reference.tanh())
                logits = torch.cat((base[..., :2] + delta, base[..., 2:]), dim=-1)
                if self.gate_context in ("prediction", "auxiliary"):
                    next_state["previous"] = self.predict_features(x, weight, logits)
                x = logits
            else:
                x = y.tanh() if i == 0 else y
        return x, next_state

    def _forward(self, td):
        x = td[self.observation_key]
        reset = td["is_init"].unsqueeze(-2)
        sequence = td.batch_dims == 2
        first = td[:, 0] if sequence else td
        state = {}
        for name, key in self.keys_by_name.items():
            stored = first.get(key, None)
            if stored is None:
                raise KeyError(f"Missing recurrent state {key}; apply the RNN primer")
            # Truncated BPTT boundary: later states must be recomputed by step.
            state[name] = stored.detach()
        if sequence:
            outputs = []
            predictions = []
            for obs, init in zip(x.unbind(1), reset.unbind(1)):
                logits, state = self.step(obs, state, init)
                outputs.append(logits)
                if (
                    self.gate_context in ("prediction", "auxiliary")
                    and torch.is_grad_enabled()
                ):
                    predictions.append(state["previous"])
            if predictions:
                target = self.encoder(x[:, 1:]).tanh().detach()
                err = (
                    (torch.stack(predictions, 1)[:, :-1] - target)
                    .square()
                    .mean(-1, keepdim=True)
                )
                valid = (~reset[:, 1:]).expand_as(err)
                active = td.get((self.agent_group, "course_active"), None)
                if active is not None:
                    valid = valid & active[:, 1:].unsqueeze(-1)
                self.prediction_loss = (err * valid).sum() / valid.sum().clamp_min(1)
            logits = torch.stack(outputs, dim=1)
            # A segment ending before its first post-update action has zero credit.
            if torch.is_grad_enabled() and not logits.requires_grad:
                logits = logits + 0 * self.layers[0].A.sum()
        else:
            freeze = td.get((self.agent_group, "han_freeze"), False)
            retention = (
                td.get((self.agent_group, "han_retention"), None)
                if self.base_mode == "interaction"
                else None
            )
            if self.gate_context in ("prediction", "weight_change"):
                logits, state = self.step(
                    x,
                    state,
                    reset,
                    freeze,
                    retention,
                    td.get((self.agent_group, "prediction_valid"), None),
                )
            else:
                logits, state = self.step(
                    x,
                    state,
                    reset,
                    freeze,
                    retention,
                    write=td.get((self.agent_group, "han_write"), None),
                )
            for name, key in self.keys_by_name.items():
                td.set(("next", *key), state[name])
        return td.set(self.out_key, logits)


@dataclass
class DifferentiableHanConfig(ModelConfig):
    hidden_size: int = 12
    d_scale: float = 0.0
    input_size: int = 9
    base_mode: str = "legacy"
    retention: float = 1.0
    adaptive_retention: bool = False
    gate_context: str = "none"
    global_retention: bool = False
    disable_plasticity: bool = False
    static_width: int = 0

    @staticmethod
    def associated_class():
        return DifferentiableHan

    @property
    def is_rnn(self):
        return True

    def get_model_state_spec(self, model_index=0):
        return Composite(
            {
                f"han_{key}_{model_index}": Unbounded(shape=shape)
                for key, shape in _state_shapes(
                    self.hidden_size,
                    self.input_size,
                    self.base_mode == "interaction",
                    self.gate_context,
                ).items()
            }
        )

    @classmethod
    def get_from_yaml(cls, path=None):
        return super().get_from_yaml(
            path or str(Path(__file__).parents[1] / "conf/model/layers/diff_han.yaml")
        )
