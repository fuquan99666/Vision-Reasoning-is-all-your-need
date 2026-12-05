"""Qwen3-VL attention capture, amplification and dynamic floor.

Transformers runs SDPA during prefill and eager attention for decode when the
model is patched. The pre-hook below flips the backend per forward pass, so the
custom eager function only affects single-token decoding steps.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch import nn


def attention_modules(model) -> list:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention

    return [module for module in model.modules()
            if isinstance(module, Qwen3VLTextAttention)]


@dataclass
class QwenAttentionState:
    image_pos: torch.Tensor | None = None
    amplify: bool = False
    alpha: float = 1.0
    floor: bool = False
    tau: float = 0.05
    floor_layers: set[int] | None = None
    run1: list[int] = field(default_factory=list)
    run2: list[int] = field(default_factory=list)
    mass_steps: list[float] = field(default_factory=list)
    floor_log: dict[int, list[tuple]] = field(default_factory=lambda: defaultdict(list))
    trace: dict[int, list[float]] = field(default_factory=lambda: defaultdict(list))

    def reset(self, image_pos=None, run1=None, run2=None) -> None:
        self.image_pos = image_pos
        self.run1 = list(run1 or [])
        self.run2 = list(run2 or [])
        self.mass_steps = []
        self.floor_log = defaultdict(list)
        self.trace = defaultdict(list)


def _softmax_weights(module, query, key, value, attention_mask, scaling):
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qm

    key_states = qm.repeat_kv(key, module.num_key_value_groups)
    value_states = qm.repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        mask = attention_mask
        if mask.dim() == 4:
            attn_weights = attn_weights + mask[:, :, :, : key_states.shape[-2]]
        else:
            attn_weights = attn_weights + mask[:, None, None, : key_states.shape[-2]]
    attn_weights = nn.functional.softmax(
        attn_weights, dim=-1, dtype=torch.float32
    ).to(query.dtype)
    return attn_weights, value_states


def _finish(module, attn_weights, value_states, dropout):
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def make_amplified_forward(state: QwenAttentionState):
    def amplified_forward(module, query, key, value, attention_mask, scaling,
                          dropout=0.0, **kwargs):
        attn_weights, value_states = _softmax_weights(
            module, query, key, value, attention_mask, scaling
        )
        if state.amplify and state.image_pos is not None and attn_weights.shape[-2] == 1:
            idx = state.image_pos.to(attn_weights.device)
            w = attn_weights.float()
            w[..., idx] *= state.alpha
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
            attn_weights = w.to(query.dtype)
        return _finish(module, attn_weights, value_states, dropout)

    return amplified_forward


def make_floored_forward(state: QwenAttentionState):
    def floored_forward(module, query, key, value, attention_mask, scaling,
                        dropout=0.0, **kwargs):
        attn_weights, value_states = _softmax_weights(
            module, query, key, value, attention_mask, scaling
        )
        if state.image_pos is not None and attn_weights.shape[-2] == 1:
            w = attn_weights.float()
            idx = state.image_pos.to(w.device)
            mass = w[..., idx].sum(-1)
            pre = mass.mean().item()
            post = pre
            ran1 = state.run1
            ran2 = state.run2
            orig = (w[..., torch.tensor(ran1, device=w.device)].sum(-1).mean().item()
                    if ran1 else 0.0)
            new = (w[..., torch.tensor(ran2, device=w.device)].sum(-1).mean().item()
                   if ran2 else 0.0)
            if state.floor and (state.floor_layers is None
                                or module.layer_idx in state.floor_layers):
                scale = torch.where(
                    mass < state.tau,
                    state.tau * (1 - mass)
                    / (mass.clamp_min(1e-9) * (1 - state.tau)),
                    torch.ones_like(mass),
                )
                w[..., idx] *= scale[:, :, None]
                w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
                attn_weights = w.to(query.dtype)
                post = w[..., idx].sum(-1).mean().item()
            state.floor_log[module.layer_idx].append((pre, post, orig, new))
        return _finish(module, attn_weights, value_states, dropout)

    return floored_forward


def install_amplified(state: QwenAttentionState) -> None:
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qm

    qm.eager_attention_forward = make_amplified_forward(state)


def install_floored(state: QwenAttentionState) -> None:
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qm

    qm.eager_attention_forward = make_floored_forward(state)


def register_hooks(model, state: QwenAttentionState, eager_layers: set[int] | None = None,
                   trace_layers: set[int] | None = None) -> list:
    """Flip eager attention for decoding and optionally record image mass."""

    def pre_hook(module, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        decoding = hs is not None and hs.shape[1] == 1
        layer_ok = eager_layers is None or module.layer_idx in eager_layers
        module.config._attn_implementation = "eager" if (decoding and layer_ok) else "sdpa"

    def fwd_hook(module, args, out):
        if state.image_pos is None or out is None or out[1] is None:
            return
        if trace_layers is not None and module.layer_idx not in trace_layers:
            return
        w = out[1][0]
        s = w[0, -1].index_select(0, state.image_pos.to(w.device)).sum().item()
        state.trace[module.layer_idx].append(s)

    hooks = []
    for module in attention_modules(model):
        hooks.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
        hooks.append(module.register_forward_hook(fwd_hook))
    return hooks


def mean_trace(state: QwenAttentionState, layers: list[int]) -> list[float]:
    lengths = [len(state.trace.get(l, [])) for l in layers if state.trace.get(l)]
    if not lengths:
        return []
    n = min(lengths)
    return [
        sum(state.trace[l][i] for l in layers if state.trace.get(l)) /
        sum(1 for l in layers if state.trace.get(l))
        for i in range(n)
    ]
