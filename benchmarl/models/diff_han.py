"""Functional Hebbian actor for recurrent PPO on single-agent navigation."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torchrl.data import Composite, Unbounded

from .common import Model, ModelConfig


def _state_shapes(hidden):
    shapes = {"phase": (1,)}
    for i, (inputs, outputs) in enumerate(((9, hidden), (hidden, 4))):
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

    def updated(self, weight, pairs, pre, post):
        a, b, c = self.activity_terms(pairs, pre, post)
        delta = a + b + c
        if self.D is not None:
            delta = delta + self.d_scale * self.D
        candidate = weight + 0.01 * delta
        norm = torch.linalg.matrix_norm(candidate, ord=2, keepdim=True)
        return candidate / norm.clamp_min(1e-8)


class DifferentiableHan(Model):
    def __init__(self, hidden_size, d_scale, **kwargs):
        super().__init__(**kwargs)
        if (
            self.n_agents != 1
            or not self.input_has_agent_dim
            or self.centralised
            or not self.share_params
            or self.input_leaf_spec.shape[-1] != 9
            or self.output_leaf_spec.shape[-1] != 4
        ):
            raise ValueError(
                "diff_han requires single-agent 9-input, 4-logit navigation"
            )
        self.observation_key = self.in_key
        self.layers = nn.ModuleList(
            [
                PlasticLayer(9, hidden_size, d_scale, self.device),
                PlasticLayer(hidden_size, 4, d_scale, self.device),
            ]
        )
        self.shapes = _state_shapes(hidden_size)
        self.keys_by_name = {
            name: (self.agent_group, f"han_{name}_{self.model_index}")
            for name in self.shapes
        }
        self.in_keys += ["is_init", *self.keys_by_name.values()]

    def step(self, x, state, reset, freeze=False):
        """Emit logits before committing the update. All leading axes stay independent."""
        # The original M=10 deque is cleared every four steps. Running sums
        # are sufficient for that window, including across collector boundaries.
        phase = torch.where(reset, 0, state["phase"])
        due = (phase == 3) & ~torch.as_tensor(freeze, device=x.device)
        next_state = {"phase": (phase + 1) % 4}
        for i, layer in enumerate(self.layers):
            weight = torch.where(
                reset.unsqueeze(-1), layer.initial, state[f"weight{i}"]
            )
            y = (x.unsqueeze(-2) @ weight).squeeze(-2)
            p, q = layer.activation_stat(x), layer.activation_stat(y)
            sums = []
            for name, value in (
                ("pairs", p.unsqueeze(-1) * q.unsqueeze(-2)),
                ("pre", p),
                ("post", q),
            ):
                key = f"{name}{i}"
                matrix = name == "pairs"
                total = (
                    torch.where(reset.unsqueeze(-1) if matrix else reset, 0, state[key])
                    + value
                )
                next_state[key] = torch.where(
                    (phase == 3).unsqueeze(-1) if matrix else phase == 3, 0, total
                )
                sums.append(total / 4)
            if due.any():
                updated = layer.updated(weight, *sums)
                weight = torch.where(due.unsqueeze(-1), updated, weight)
            next_state[f"weight{i}"] = weight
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
            for obs, init in zip(x.unbind(1), reset.unbind(1)):
                logits, state = self.step(obs, state, init)
                outputs.append(logits)
            logits = torch.stack(outputs, dim=1)
            # A segment ending before its first post-update action has zero credit.
            if torch.is_grad_enabled() and not logits.requires_grad:
                logits = logits + 0 * self.layers[0].A.sum()
        else:
            freeze = td.get((self.agent_group, "han_freeze"), False)
            logits, state = self.step(x, state, reset, freeze)
            for name, key in self.keys_by_name.items():
                td.set(("next", *key), state[name])
        return td.set(self.out_key, logits)


@dataclass
class DifferentiableHanConfig(ModelConfig):
    hidden_size: int = 12
    d_scale: float = 0.0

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
                for key, shape in _state_shapes(self.hidden_size).items()
            }
        )

    @classmethod
    def get_from_yaml(cls, path=None):
        return super().get_from_yaml(
            path or str(Path(__file__).parents[1] / "conf/model/layers/diff_han.yaml")
        )
