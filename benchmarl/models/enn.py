#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#
"""Engram Neural Network (ENN) recurrent actor.

PyTorch port of the standard ``EngramCell`` from
https://github.com/danielathome19/Engram-Neural-Network
(``tensorflow_engram/layers.py`` @ abe0192), adapted to BenchMARL.

One step of the cell, for every (env, agent) sample independently::

    z_t   = LN(relu(W_enc x_t))                       # encoding
    E     = M + alpha * H_{t-1}                       # effective memory
    a_t   = softmax(cos(z_t, E) / tau_eff)            # cosine attention
    m_t   = a_t @ E                                   # memory read
    h_t   = LN(relu(W_out relu(W_int [z_t, m_t, h_{t-1}])))
    H_t   = clip((1 - eta) H_{t-1} + eta * (a_t ⊗ z_t), -c, c)

Differences from the reference, by design:

* ``M`` is a trainable parameter shared by all agents (the reference also
  never writes to it). ``h`` and ``H`` are per (env, agent): the reference
  averages the Hebbian update over the batch, which would mix memory across
  environments and agents, so that averaging is removed.
* Initial ``h`` and ``H`` are zeros (the reference uses small random values)
  so that episode resets are deterministic.
* The exploration noise on the Hebbian update defaults to 0 so that rollout
  and replay produce identical action distributions.

Recurrent state lives in the TensorDict under
``(group, "enn_h_{i}")`` and ``(group, "enn_trace_{i}")``. The keys carry no
leading underscore on purpose: torchrl collectors drop ``_``-prefixed keys,
and the state must reach the replay buffer so that a PPO minibatch segment
can restart from the memory recorded at its first step.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, MISSING
from typing import Optional, Sequence, Type

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase
from tensordict.utils import expand_as_right, unravel_key_list
from torch import nn
from torchrl.data.tensor_specs import Composite, Unbounded
from torchrl.modules import MultiAgentMLP

from benchmarl.models.common import Model, ModelConfig
from benchmarl.utils import DEVICE_TYPING


class EngramCell(nn.Module):
    """Single standard Engram cell operating on a flat batch ``(N, F)``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        memory_size: int,
        hebbian_lr: float,
        scale_factor: float,
        temperature: float,
        sparsity_strength: float,
        use_layer_norm: bool,
        trace_clip: float,
        hebbian_noise_std: float,
        hidden_smoothing: float,
        device: DEVICE_TYPING,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.memory_size = memory_size
        self.hebbian_lr = hebbian_lr
        self.scale_factor = scale_factor
        self.trace_clip = trace_clip
        self.hebbian_noise_std = hebbian_noise_std
        self.use_layer_norm = use_layer_norm
        # EMA coefficient for the low-pass-filtered hidden state that feeds
        # back into the cell. 0 disables smoothing (standard ENN); higher
        # values (e.g. 0.3-0.7) low-pass the recurrent pathway the way a
        # GRU's interpolation gate does, which damps observation jitter.
        self.hidden_smoothing = hidden_smoothing
        # Same effective temperature as the reference implementation.
        self.effective_temperature = temperature / (1.0 + sparsity_strength * 10.0)

        self.input_encoder = nn.Linear(input_size, hidden_size, device=device)
        self.hidden_integrator = nn.Linear(
            3 * hidden_size, 3 * hidden_size, device=device
        )
        self.output_dense = nn.Linear(3 * hidden_size, hidden_size, device=device)
        for layer in (self.input_encoder, self.hidden_integrator, self.output_dense):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

        self.memory_bank = nn.Parameter(
            torch.empty(memory_size, hidden_size, device=device)
        )
        nn.init.xavier_uniform_(self.memory_bank)

        if use_layer_norm:
            self.layer_norm1 = nn.LayerNorm(hidden_size, eps=1e-6, device=device)
            self.layer_norm2 = nn.LayerNorm(hidden_size, eps=1e-6, device=device)

    def forward(self, x, h, trace):
        """x: (N, F), h: (N, D), trace: (N, K, D) -> (h_t, trace_t)."""
        z = F.relu(self.input_encoder(x))
        if self.use_layer_norm:
            z = self.layer_norm1(z)

        effective_memory = self.memory_bank + self.scale_factor * trace  # (N, K, D)
        sim = torch.einsum(
            "nd,nkd->nk",
            F.normalize(z, dim=-1, eps=1e-12),
            F.normalize(effective_memory, dim=-1, eps=1e-12),
        )
        attention = torch.softmax(sim / self.effective_temperature, dim=-1)
        read = torch.einsum("nk,nkd->nd", attention, effective_memory)

        combined = F.relu(self.hidden_integrator(torch.cat([z, read, h], dim=-1)))
        h_raw = F.relu(self.output_dense(combined))
        if self.use_layer_norm:
            h_raw = self.layer_norm2(h_raw)
        # Low-pass filter the hidden state carried to the next step. The
        # smoothing operates on the same scale as h (both post-norm when
        # layer norm is on), so a single jump in the observation decays
        # geometrically instead of persisting or vanishing abruptly.
        h_new = (1.0 - self.hidden_smoothing) * h_raw + self.hidden_smoothing * h

        # Per-sample Hebbian write: no averaging across envs or agents.
        update = attention.unsqueeze(-1) * z.unsqueeze(-2)  # (N, K, D)
        if self.hebbian_noise_std > 0 and self.training:
            update = update + self.hebbian_noise_std * torch.randn_like(update)
        trace_new = (1.0 - self.hebbian_lr) * trace + self.hebbian_lr * update
        trace_new = trace_new.clamp(-self.trace_clip, self.trace_clip)
        return h_new, trace_new


class EngramModel(Model):
    r"""Standard Engram Neural Network as a BenchMARL recurrent actor.

    The cell output (``hidden_size`` features) goes through an MLP head
    (``mlp_*`` arguments), as in :class:`~benchmarl.models.Gru`.

    Only decentralised, parameter-shared use with per-agent inputs is
    supported (the usual IPPO/MAPPO actor). The memory bank ``M`` is shared
    by all agents; ``h`` and the Hebbian trace ``H`` are kept per agent and
    per environment.

    Args:
        hidden_size (int): size of ``z``, ``h`` and each memory slot.
        memory_size (int): number of memory slots ``K``.
        hebbian_lr (float): ``eta``, Hebbian learning / decay rate of ``H``.
        scale_factor (float): ``alpha`` in ``M + alpha * H``. ``0`` gives the
            no-trace ablation (``H`` is still updated but never read).
        temperature (float): attention softmax temperature.
        sparsity_strength (float): sharpens the attention via
            ``temperature / (1 + 10 * sparsity_strength)``.
        use_layer_norm (bool): apply LayerNorm to ``z`` and ``h``.
        trace_clip (float): ``H`` is clipped to ``[-trace_clip, trace_clip]``.
        hebbian_noise_std (float): std of Gaussian noise on the Hebbian
            update (reference uses 0.001). Breaks rollout/replay equality
            when non-zero.
        hidden_smoothing (float): EMA coefficient of the low-pass-filtered
            recurrent hidden state. ``0`` is the standard ENN; ``0.3-0.7``
            damps observation jitter the way a GRU's interpolation gate
            does. Not part of the reference implementation.
    """

    def __init__(
        self,
        hidden_size: int,
        memory_size: int,
        hebbian_lr: float,
        scale_factor: float,
        temperature: float,
        sparsity_strength: float,
        use_layer_norm: bool,
        trace_clip: float,
        hebbian_noise_std: float,
        hidden_smoothing: float = 0.0,
        **kwargs,
    ):
        super().__init__(
            input_spec=kwargs.pop("input_spec"),
            output_spec=kwargs.pop("output_spec"),
            agent_group=kwargs.pop("agent_group"),
            input_has_agent_dim=kwargs.pop("input_has_agent_dim"),
            n_agents=kwargs.pop("n_agents"),
            centralised=kwargs.pop("centralised"),
            share_params=kwargs.pop("share_params"),
            device=kwargs.pop("device"),
            action_spec=kwargs.pop("action_spec"),
            model_index=kwargs.pop("model_index"),
            is_critic=kwargs.pop("is_critic"),
        )
        self.hidden_size = hidden_size
        self.memory_size = memory_size

        self.h_key = (self.agent_group, f"enn_h_{self.model_index}")
        self.trace_key = (self.agent_group, f"enn_trace_{self.model_index}")
        self.rnn_keys = unravel_key_list(["is_init", self.h_key, self.trace_key])
        self.in_keys += self.rnn_keys

        self.input_features = sum(
            spec.shape[-1] for spec in self.input_spec.values(True, True)
        )
        self.output_features = self.output_leaf_spec.shape[-1]

        self.cell = EngramCell(
            input_size=self.input_features,
            hidden_size=hidden_size,
            memory_size=memory_size,
            hebbian_lr=hebbian_lr,
            scale_factor=scale_factor,
            temperature=temperature,
            sparsity_strength=sparsity_strength,
            use_layer_norm=use_layer_norm,
            trace_clip=trace_clip,
            hebbian_noise_std=hebbian_noise_std,
            hidden_smoothing=hidden_smoothing,
            device=self.device,
        )

        mlp_net_kwargs = {
            "_".join(k.split("_")[1:]): v
            for k, v in kwargs.items()
            if k.startswith("mlp_")
        }
        self.mlp = MultiAgentMLP(
            n_agent_inputs=hidden_size,
            n_agent_outputs=self.output_features,
            n_agents=self.n_agents,
            centralised=False,
            share_params=True,
            device=self.device,
            **mlp_net_kwargs,
        )

    def _perform_checks(self):
        super()._perform_checks()
        if not self.input_has_agent_dim or not self.output_has_agent_dim:
            raise ValueError(
                "EngramModel needs per-agent inputs and outputs (use it as the "
                "actor; use an MLP critic)."
            )
        if self.centralised or not self.share_params:
            raise ValueError(
                "EngramModel supports only decentralised, parameter-shared use "
                "(centralised=False, share_params=True)."
            )
        for key, spec in self.input_spec.items(True, True):
            if len(spec.shape) != 2 or spec.shape[0] != self.n_agents:
                raise ValueError(
                    f"EngramModel input {key} must have shape (n_agents, F), "
                    f"got {spec.shape}"
                )

    def _zeros_like_state(self, batch_shape):
        h = torch.zeros(
            (*batch_shape, self.n_agents, self.hidden_size), device=self.device
        )
        trace = torch.zeros(
            (*batch_shape, self.n_agents, self.memory_size, self.hidden_size),
            device=self.device,
        )
        return h, trace

    def _step(self, x, h, trace, is_init):
        """x (*B, A, F), h (*B, A, D), trace (*B, A, K, D), is_init (*B, 1)."""
        reset = is_init.unsqueeze(-2)  # (*B, 1, 1) broadcasts over agents
        h = torch.where(expand_as_right(reset, h), 0.0, h)
        trace = torch.where(expand_as_right(reset, trace), 0.0, trace)
        lead = x.shape[:-1]  # (*B, A)
        h_new, trace_new = self.cell(
            x.reshape(-1, x.shape[-1]),
            h.reshape(-1, self.hidden_size),
            trace.reshape(-1, self.memory_size, self.hidden_size),
        )
        return (
            h_new.reshape(*lead, self.hidden_size),
            trace_new.reshape(*lead, self.memory_size, self.hidden_size),
        )

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        x = torch.cat(
            [tensordict.get(k) for k in self.in_keys if k not in self.rnn_keys],
            dim=-1,
        )
        is_init = tensordict.get("is_init")
        h0 = tensordict.get(self.h_key, None)
        trace0 = tensordict.get(self.trace_key, None)
        # Sequence mode: replay over (batch, time) segments. Collection and
        # evaluation see a single step with batch_dims <= 1.
        sequence = tensordict.batch_dims == 2

        if not sequence:
            if h0 is None:
                h0, trace0 = self._zeros_like_state(tensordict.batch_size)
            h_n, trace_n = self._step(x, h0, trace0, is_init)
            out = h_n
            tensordict.set(("next", *self.h_key), h_n)
            tensordict.set(("next", *self.trace_key), trace_n)
        else:
            batch, seq = tensordict.batch_size
            if h0 is None:
                # No stored state: start every segment from zeros.
                h, trace = self._zeros_like_state((batch,))
            else:
                # Restart each segment from the memory recorded at its
                # first step during collection.
                h, trace = h0[:, 0], trace0[:, 0]
            outs = []
            for t in range(seq):
                h, trace = self._step(x[:, t], h, trace, is_init[:, t])
                outs.append(h)
            out = torch.stack(outs, dim=1)

        tensordict.set(self.out_key, self.mlp(out))
        return tensordict


@dataclass
class EngramConfig(ModelConfig):
    """Dataclass config for a :class:`~benchmarl.models.EngramModel`."""

    hidden_size: int = MISSING
    memory_size: int = MISSING
    hebbian_lr: float = MISSING
    scale_factor: float = MISSING
    temperature: float = MISSING
    sparsity_strength: float = MISSING
    use_layer_norm: bool = MISSING
    trace_clip: float = MISSING
    hebbian_noise_std: float = MISSING

    mlp_num_cells: Sequence[int] = MISSING
    mlp_layer_class: Type[nn.Module] = MISSING
    mlp_activation_class: Type[nn.Module] = MISSING

    mlp_activation_kwargs: Optional[dict] = None
    mlp_norm_class: Type[nn.Module] = None
    mlp_norm_kwargs: Optional[dict] = None
    hidden_smoothing: float = 0.0

    @staticmethod
    def associated_class():
        return EngramModel

    @classmethod
    def get_from_yaml(cls, path: Optional[str] = None):
        # The yaml is named after the registry key ("enn"), not the class.
        if path is None:
            path = str(
                pathlib.Path(__file__).parent.parent
                / "conf"
                / "model"
                / "layers"
                / "enn.yaml"
            )
        return super().get_from_yaml(path)

    @property
    def is_rnn(self) -> bool:
        return True

    def get_model_state_spec(self, model_index: int = 0) -> Composite:
        return Composite(
            {
                f"enn_h_{model_index}": Unbounded(shape=(self.hidden_size,)),
                f"enn_trace_{model_index}": Unbounded(
                    shape=(self.memory_size, self.hidden_size)
                ),
            }
        )
