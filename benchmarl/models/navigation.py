"""Deployment actors sharing the same local kinematics and ordered scan format."""

from dataclasses import dataclass

import torch
from torch import nn
from torchrl.data import Composite, Unbounded

from .common import Model, ModelConfig
from .diff_han import DifferentiableHan, _state_shapes
from .navigation_memory import LEGACY_TRIALS, MEMORY_TRIALS, MemoryPolicy, memory_shapes

HAN_MODELS = ("fixed", "F1", "F3", "F6", "adaptive")
MODELS = ("mlp", "H0", "gru", "lstm", "long", "lstp", *HAN_MODELS)
STUDY_MODELS = (*LEGACY_TRIALS, *MEMORY_TRIALS)
CONTEXT = {
    "fixed": "none",
    "F1": "weight",
    "F3": "prediction",
    "F6": "weight_change",
    "adaptive": "feedback",
    **dict.fromkeys(LEGACY_TRIALS, "feedback"),
}


class ScanEncoder(nn.Module):
    def __init__(self, rays, history, width, encoder):
        super().__init__()
        self.rays, self.history = rays, history
        self.conv = None
        size = rays * history
        if encoder == "cnn":
            # Circular boundaries, stride one. Preserve angular location through fusion.
            self.conv = nn.Sequential(
                nn.Conv1d(history, 4, 5, padding=2, padding_mode="circular"),
                nn.ELU(),
                nn.Conv1d(4, 2, 3, padding=1, padding_mode="circular"),
                nn.ELU(),
            )
            size = 2 * rays
        elif encoder != "linear":
            raise ValueError(encoder)
        self.fuse = nn.Linear(6 + size, width)

    def forward(self, x):
        if self.conv is not None:
            y = self.conv(x[..., 6:].reshape(-1, self.history, self.rays))
            x = torch.cat((x[..., :6], y.reshape(*x.shape[:-1], -1)), -1)
        return self.fuse(x)


class NavigationHan(DifferentiableHan):
    def __init__(self, kind, rays, history, width, encoder, **kwargs):
        super().__init__(
            hidden_size=width,
            input_size=6 + rays * history,
            d_scale=1.0,
            base_mode="interaction",
            navigation_input=True,
            gate_context=CONTEXT[kind],
            adaptive_retention=kind != "fixed",
            retention=0.9 if kind == "fixed" else 1.0,
            **kwargs,
        )
        self.encoder = ScanEncoder(rays, history, width, encoder).to(self.device)
        if kind in LEGACY_TRIALS:
            self.write_each_step = kind != "L01"
            layer = self.layers[0]
            if kind != "L10":
                layer.D = None
            if kind in ("L12", "L13", "L14"):
                layer.B = nn.Parameter(layer.B[0].detach().clone())
                layer.C = nn.Parameter(layer.C[0].detach().clone())
            layer.squash_activity = kind in ("L13", "L14")
            layer.bounded = kind == "L14"


class PaperActor(nn.Module):
    """All-direction adaptations of Long et al. and LSTP-Nav (arXiv 2408.16370v5)."""

    def __init__(self, kind, rays, history, width):
        super().__init__()
        self.kind, self.rays, self.history = kind, rays, history
        if kind == "long":
            self.scan = nn.Sequential(
                nn.Conv1d(history, 32, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(32, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * (rays // 4), width),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(width + 6, width // 2), nn.ReLU(), nn.Linear(width // 2, 4)
            )
        else:
            self.gru = nn.GRU(rays, width, 2, batch_first=True)
            self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
            self.kin = nn.Linear(6, width)
            self.residual = nn.Sequential(nn.ELU(), nn.Linear(width, width), nn.ELU())
            self.head = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.ELU(),
                nn.Linear(width, width // 2),
                nn.ELU(),
                nn.Linear(width // 2, 4),
            )

    def forward(self, x):
        scans = x[..., 6:].reshape(-1, self.history, self.rays)
        local = x[..., :6].reshape(-1, 6)
        if self.kind == "long":
            z = self.scan(scans)
        else:
            seq, _ = self.gru(scans)
            z = self.attention(seq[:, -1:], seq, seq, need_weights=False)[0][:, 0]
            local = self.kin(local)
            local = local + self.residual(local)
        return self.head(torch.cat((z, local), -1)).reshape(*x.shape[:-1], 4)


def recurrent_shapes(kind, width):
    if kind in MEMORY_TRIALS:
        return memory_shapes(kind)
    if kind in (*HAN_MODELS, *LEGACY_TRIALS):
        return _state_shapes(width, 0, True, CONTEXT[kind])
    return {k: (width,) for k in {"gru": ["h"], "lstm": ["h", "c"]}.get(kind, [])}


class NavigationControl(Model):
    def __init__(self, kind, rays, history, width, encoder, **kwargs):
        super().__init__(**kwargs)
        if (
            not self.share_params
            or self.centralised
            or self.input_leaf_spec.shape[-1] != 6 + rays * history
            or self.output_leaf_spec.shape[-1] != 4
        ):
            raise ValueError("Expected a shared local continuous navigation actor")
        self.observation_key = self.in_key
        self.kind = kind
        self.shapes = recurrent_shapes(kind, width)
        self.keys_by_name = {
            k: (self.agent_group, f"nav_{k}_{self.model_index}") for k in self.shapes
        }
        if self.shapes:
            self.in_keys += ["is_init", *self.keys_by_name.values()]
        if kind in MEMORY_TRIALS:
            self.study = MemoryPolicy(kind)
        elif kind in ("long", "lstp"):
            self.paper = PaperActor(kind, rays, history, width)
        else:
            self.encoder = ScanEncoder(rays, history, width, encoder)
            self.action_head = nn.Linear(width, 4)
            if kind in ("gru", "lstm"):
                self.cell = (nn.GRUCell if kind == "gru" else nn.LSTMCell)(width, width)
            if kind == "H0":
                units = round((5 * width * width // 2 + width) / (width + 2))
                self.static = nn.Sequential(
                    nn.Linear(width, units, bias=False),
                    nn.Tanh(),
                    nn.Linear(units, 2, bias=False),
                )
                nn.init.zeros_(self.static[-1].weight)
        self.to(self.device)

    def step(self, x, state, reset):
        if self.kind in MEMORY_TRIALS:
            return self.study(x, state, reset)
        if self.kind in ("long", "lstp"):
            return self.paper(x), {}
        z = self.encoder(x).tanh()
        if self.shapes:
            old = [
                torch.where(reset, 0.0, state[k]).flatten(0, -2) for k in self.shapes
            ]
            if self.kind == "gru":
                z = self.cell(z.flatten(0, -2), old[0]).reshape_as(z)
                state = {"h": z}
            else:
                h, c = self.cell(z.flatten(0, -2), tuple(old))
                z = h.reshape_as(z)
                state = {"h": z, "c": c.reshape_as(z)}
        out = self.action_head(z)
        if self.kind == "H0":
            out = torch.cat((out[..., :2] + self.static(z), out[..., 2:]), -1)
        return out, state

    def _forward(self, td):
        x = td[self.observation_key]
        if not self.shapes:
            return td.set(self.out_key, self.step(x, {}, None)[0])
        sequence = td.batch_dims == 2
        first = td[:, 0] if sequence else td
        state = {k: first[key].detach() for k, key in self.keys_by_name.items()}
        reset = td["is_init"].unsqueeze(-2)
        if sequence:
            outputs = []
            for obs, init in zip(x.unbind(1), reset.unbind(1)):
                out, state = self.step(obs, state, init)
                outputs.append(out)
            out = torch.stack(outputs, 1)
        else:
            out, state = self.step(x, state, reset)
            for k, key in self.keys_by_name.items():
                td.set(("next", *key), state[k])
        return td.set(self.out_key, out)


@dataclass
class NavigationConfig(ModelConfig):
    kind: str = "adaptive"
    rays: int = 64
    history: int = 1
    width: int = 16
    encoder: str = "cnn"

    def __post_init__(self):
        if self.kind in (*MEMORY_TRIALS, *LEGACY_TRIALS) and (
            self.rays,
            self.history,
            self.width,
            self.encoder,
        ) != (32, 3, 16, "cnn"):
            raise ValueError(
                "The navigation study uses 32 rays, three scans and CNN width 16"
            )
        if self.kind in ("long", "lstp"):
            self.encoder = "paper"
        if (
            self.kind not in (*MODELS, *STUDY_MODELS)
            or self.rays not in (16, 32, 64, 128)
            or self.history not in (1, 3, 5)
            or self.width < 4
            or self.width % 2
            or self.kind == "lstp"
            and self.width % 4
        ):
            raise ValueError("Invalid navigation model, resolution, history or width")

    def associated_class(self):
        return (
            NavigationHan
            if self.kind in (*HAN_MODELS, *LEGACY_TRIALS)
            else NavigationControl
        )

    @property
    def is_rnn(self):
        return self.kind in (*HAN_MODELS, "gru", "lstm", *STUDY_MODELS)

    def get_model_state_spec(self, model_index=0):
        prefix = "han" if self.kind in (*HAN_MODELS, *LEGACY_TRIALS) else "nav"
        return Composite(
            {
                f"{prefix}_{k}_{model_index}": Unbounded(shape=shape)
                for k, shape in recurrent_shapes(self.kind, self.width).items()
            }
        )

    def actor(self, n_agents=4):
        def spec(key, size):
            return Composite(
                {
                    "agents": Composite(
                        {key: Unbounded((n_agents, size))}, shape=(n_agents,)
                    )
                }
            )

        return self.get_model(
            spec("observation", 6 + self.rays * self.history),
            spec("logits", 4),
            "agents",
            True,
            n_agents,
            False,
            True,
            "cpu",
            None,
        )
