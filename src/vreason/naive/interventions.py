"""Low-coupling intervention controllers for the five naive visual-attention methods.

Each controller implements only the lifecycle hooks it needs on :class:`BaseIntervention`:
  1. ``PromptStrategy``            — M1: Query-Before-Image + Visual-First Prefill.
  2. ``VisualHeadFloorController`` — M2: Sink-immune visual-head selection (``causal_delta``,
                                         ``value_norm``, ``raw_mass``) + relative floor.
  3. ``CotWindowController``       — M3: StreamingLLM Pre-RoPE hard window (W=256/512/784,
                                         preserving Prefill + 4 Decode Sinks) & soft bias (-1).
  4. ``MRoPEController``           — M4: 4A fractional MRoPE step (all / T-only, delta=0.25)
                                         & 4B in-place image Key refresh (N=256 + fallback).
  5. ``KvMaskedVCDController``     — M5: Shared-KV image-masked contrastive decoding
                                         (alpha=0.5, beta=0.1 plausibility safety valve +
                                         lossless singleton skip).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..diagnostics.attention import REGION_NAMES, SpanTracker, _resolve_attention_modules
from .cache_utils import (
    cache_num_layers,
    evict_cache_index,
    get_layer_kv,
    make_3axis_mrope_positions,
    make_contiguous_1d_mrope_positions,
    make_readonly_cache_view,
    rotate_keys_with_mrope,
    set_layer_kv,
)


# --------------------------------------------------------------------------- Shared helpers

def build_prompt_with_order(
    processor: Any,
    question: str,
    n_images: int,
    *,
    system_prompt: str | None = None,
    reverse_input: bool = False,
    prefill_text: str | None = None,
) -> str:
    """Build a ChatML single-turn prompt with configurable image/question order and assistant prefill."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    img_items: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    txt_item: dict[str, Any] = {"type": "text", "text": question}
    content = ([txt_item] + img_items) if reverse_input else (img_items + [txt_item])
    messages.append({"role": "user", "content": content})
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if prefill_text:
        prompt = prompt + prefill_text
    return prompt


def evict_span_tracker_index(span_tracker: SpanTracker, drop_idx: int) -> None:
    """Drop KV position ``drop_idx`` from a ``SpanTracker`` and shift higher indices by -1."""
    if drop_idx < 0 or drop_idx >= span_tracker.total_len:
        return
    for name in REGION_NAMES:
        idxs = span_tracker.regions[name]
        if idxs:
            span_tracker.regions[name] = [
                (i - 1 if i > drop_idx else i) for i in idxs if i != drop_idx
            ]
    span_tracker.image_orig_runs = [
        [(i - 1 if i > drop_idx else i) for i in run if i != drop_idx]
        for run in span_tracker.image_orig_runs
    ]
    span_tracker.image_orig_runs = [r for r in span_tracker.image_orig_runs if r]
    span_tracker.injected_image_runs = [
        [(i - 1 if i > drop_idx else i) for i in run if i != drop_idx]
        for run in span_tracker.injected_image_runs
    ]
    span_tracker.injected_image_runs = [r for r in span_tracker.injected_image_runs if r]
    span_tracker.total_len -= 1


def build_4d_additive_mask(
    total_len: int,
    *,
    device: Any,
    dtype: Any,
    masked_indices: list[int] | None = None,
    bias_indices: list[int] | None = None,
    bias_value: float = 0.0,
) -> Any:
    """Create a 4D ``(1, 1, 1, total_len)`` additive attention mask for single-token decode."""
    import torch

    mask = torch.zeros((1, 1, 1, total_len), dtype=dtype, device=device)
    if bias_indices and bias_value != 0.0:
        valid = [i for i in bias_indices if 0 <= i < total_len]
        if valid:
            mask[0, 0, 0, valid] = float(bias_value)
    if masked_indices:
        valid_m = [i for i in masked_indices if 0 <= i < total_len]
        if valid_m:
            mask[0, 0, 0, valid_m] = torch.finfo(dtype).min
    return mask


# --------------------------------------------------------------------------- Base lifecycle contract

class BaseIntervention:
    """Composable lifecycle hooks invoked by :class:`Qwen3VLNaiveEngine`."""

    name: str = "baseline"

    def build_prompt(
        self,
        processor: Any,
        question: str,
        n_images: int,
        base_system_prompt: str | None,
    ) -> str:
        return build_prompt_with_order(
            processor,
            question,
            n_images,
            system_prompt=base_system_prompt,
            reverse_input=False,
            prefill_text=None,
        )

    def setup(
        self,
        *,
        engine: Any,
        span_tracker: SpanTracker,
        prefill_len: int,
        prefill_rope_pos: int,
        grid_hw: tuple[int, int] | None,
        past_kv: Any,
    ) -> None:
        """Called once right after prefill and AFTER ``DiagnosticAttentionTracer`` hooks exist."""

    def on_before_step(
        self,
        *,
        step: int,
        in_think: bool,
        is_think_end_candidate: bool,
        kv_len: int,
        cur_rope: float,
        past_kv: Any,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> tuple[int, float, list[dict[str, Any]]]:
        """Optional pre-step KV mutation (e.g. window eviction or RoPE refresh).

        Returns ``(new_kv_len, new_cur_rope, new_events)``.
        """
        return kv_len, cur_rope, []

    def get_step_position_ids(
        self,
        *,
        step: int,
        in_think: bool,
        cur_rope: float,
        device: Any,
    ) -> Any:
        """Return ``(3, 1, 1)`` MRoPE ``position_ids`` for the current single-token decode step."""
        return make_contiguous_1d_mrope_positions(cur_rope, 1, device=device)

    def get_step_attention_mask(
        self,
        *,
        step: int,
        in_think: bool,
        total_len: int,
        span_tracker: SpanTracker,
        device: Any,
        dtype: Any,
    ) -> Any | None:
        """Return an optional 4D additive mask ``(1, 1, 1, total_len)`` (or ``None`` for standard)."""
        return None

    def on_after_forward(
        self,
        *,
        step: int,
        in_think: bool,
        tok_embeds: Any,
        pos_ids: Any,
        logits_full: Any,
        past_kv: Any,
        kv_len_before: int,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> Any:
        """Called immediately after the normal decode forward; may return modified logits."""
        return logits_full

    def advance_rope(self, *, step: int, in_think: bool, cur_rope: float) -> float:
        """Return updated logical ``cur_rope`` after the current decode step."""
        return cur_rope + 1.0

    def extra_metrics(self) -> dict[str, Any]:
        """Return JSON-serializable summary metrics recorded on the sample JSONL line."""
        return {}

    def annotated_prefix(self) -> str:
        """Optional prefix shown at the start of ``annotated_output`` (for human case review)."""
        return ""

    def cleanup(self) -> None:
        """Always called in ``finally`` to remove hooks and restore patched functions."""


# --------------------------------------------------------------------------- M1: Prompt & Prefill

@dataclass
class PromptStrategy(BaseIntervention):
    """M1: Query-Before-Image ordering and Visual-First ``<think>`` prefill."""

    condition: str = "baseline"
    reverse_input: bool = False
    use_visual_prefill: bool = False
    visual_system_prompt: str | None = None
    visual_prefill_text: str | None = None

    def __post_init__(self) -> None:
        self.name = self.condition

    def build_prompt(
        self,
        processor: Any,
        question: str,
        n_images: int,
        base_system_prompt: str | None,
    ) -> str:
        sys_prompt = self.visual_system_prompt if self.use_visual_prefill else base_system_prompt
        prefill = self.visual_prefill_text if self.use_visual_prefill else None
        return build_prompt_with_order(
            processor,
            question,
            n_images,
            system_prompt=sys_prompt,
            reverse_input=self.reverse_input,
            prefill_text=prefill,
        )

    def extra_metrics(self) -> dict[str, Any]:
        return {
            "prompt_reverse_input": self.reverse_input,
            "prompt_use_visual_prefill": self.use_visual_prefill,
            "prompt_prefill_text": self.visual_prefill_text if self.use_visual_prefill else "",
        }

    def annotated_prefix(self) -> str:
        if self.use_visual_prefill and self.visual_prefill_text:
            return f"[PREFILL] {self.visual_prefill_text}"
        return ""


# --------------------------------------------------------------------------- M2: Visual-Head Relative Floor

def _repeat_kv_local(hidden_states: Any, n_rep: int) -> Any:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def select_top_visual_heads(
    scores_by_layer: dict[int, np.ndarray],
    baseline_mass_by_layer: dict[int, np.ndarray],
    *,
    top_ratio: float,
    min_baseline_mass: float,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Select global Top-``top_ratio`` ``(layer, head)`` pairs by score above ``min_baseline_mass``.

    Returns ``(mask_by_layer, baseline_mass_by_layer)`` where ``mask_by_layer[lid]`` is a
    boolean ``(num_heads,)`` array.
    """
    candidates: list[tuple[float, int, int]] = []
    masks: dict[int, np.ndarray] = {}
    for lid, scores in sorted(scores_by_layer.items()):
        arr = np.asarray(scores, dtype=np.float64)
        bm = np.asarray(baseline_mass_by_layer[lid], dtype=np.float64)
        masks[lid] = np.zeros(arr.shape[0], dtype=bool)
        for hid in range(arr.shape[0]):
            if bm[hid] >= min_baseline_mass and np.isfinite(arr[hid]):
                candidates.append((float(arr[hid]), lid, hid))

    if not candidates:
        return masks, baseline_mass_by_layer

    candidates.sort(key=lambda item: item[0], reverse=True)
    k = max(1, round(len(candidates) * float(top_ratio)))
    for _, lid, hid in candidates[:k]:
        masks[lid][hid] = True
    return masks, baseline_mass_by_layer


class VisualHeadFloorController(BaseIntervention):
    """M2: Sink-immune visual-head selection + per-head relative attention floor.

    Supports three selection modes:
      - ``causal_delta``: 1 counterfactual image-masked pass at step 0; ranks heads by
        relative output shift ``||o_full - o_blind||_2 / (||o_full||_2 + eps)``.
      - ``value_norm``  : zero extra forward passes; ranks heads by value-weighted visual
        output ratio ``||o_vis||_2 / (||o_vis||_2 + ||o_non||_2 + eps)`` aggregated over
        ``[calib_start_step, calib_start_step + calib_steps)`` (skipping early sink tokens).
      - ``raw_mass``    : naive baseline using mean raw image attention mass over the first
        ``raw_calib_steps`` decode steps.
    """

    def __init__(
        self,
        *,
        mode: str,
        reverse_input: bool = True,
        top_ratio: float = 0.30,
        gamma: float = 0.50,
        max_scale: float = 4.0,
        calib_start_step: int = 4,
        calib_steps: int = 8,
        raw_calib_steps: int = 4,
        floor_layers: tuple[int, ...] = tuple(range(8, 36)),
        min_baseline_mass: float = 1e-4,
    ) -> None:
        self.name = mode
        self.mode = mode
        self.reverse_input = reverse_input
        self.top_ratio = float(top_ratio)
        self.gamma = float(gamma)
        self.max_scale = float(max_scale)
        self.calib_start_step = int(calib_start_step)
        self.calib_steps = int(calib_steps)
        self.raw_calib_steps = int(raw_calib_steps)
        self.requested_layers = set(int(l) for l in floor_layers)
        self.min_baseline_mass = float(min_baseline_mass)

        self._hooks: list[Any] = []
        self._orig_eager: Any = None
        self._patched_module: Any = None
        self._orig_impls: dict[int, Any] = {}
        self._modules: list[Any] = []
        self._target_layers: set[int] = set()
        self._image_indices: list[int] = []

        # Live state during generation
        self._phase: str = "idle"  # idle | calib_full | calib_blind | calib_val | calib_raw | active
        self._full_out_buf: dict[int, Any] = {}
        self._blind_out_buf: dict[int, Any] = {}
        self._mass_step0_buf: dict[int, np.ndarray] = {}
        self._val_score_hist: dict[int, list[np.ndarray]] = {}
        self._mass_hist: dict[int, list[np.ndarray]] = {}

        # Finalized per-layer head masks & thresholds (tensors on model device)
        self._head_mask_t: dict[int, Any] = {}
        self._head_tau_t: dict[int, Any] = {}
        self._selected_counts: dict[int, int] = {}
        self._total_candidate_heads: int = 0
        self._floor_eval_heads: int = 0
        self._floor_triggered_heads: int = 0
        self._calibrated: bool = False

    def build_prompt(
        self,
        processor: Any,
        question: str,
        n_images: int,
        base_system_prompt: str | None,
    ) -> str:
        return build_prompt_with_order(
            processor,
            question,
            n_images,
            system_prompt=base_system_prompt,
            reverse_input=self.reverse_input,
            prefill_text=None,
        )

    def _resolve_eager_patch_target(self, engine: Any) -> Any:
        # Prefer custom hookable target on mock models if exposed, else transformers qwen3_vl.
        if hasattr(engine.model, "_eager_attention_holder"):
            return engine.model._eager_attention_holder
        try:
            from transformers.models.qwen3_vl import modeling_qwen3_vl as qm

            return qm
        except ImportError:
            return None

    def _make_eager_forward(self):
        import torch
        from torch import nn

        ctrl = self

        def custom_eager_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=0.0,
            **kwargs,
        ):
            n_rep = int(getattr(module, "num_key_value_groups", 1))
            key_states = _repeat_kv_local(key, n_rep)
            value_states = _repeat_kv_local(value, n_rep)

            attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                if attention_mask.dim() == 4:
                    attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
                else:
                    attn_weights = attn_weights + attention_mask[:, None, None, : key_states.shape[-2]]
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

            lid = int(getattr(module, "layer_idx", -1))
            is_single_decode = attn_weights.shape[-2] == 1
            if is_single_decode and lid in ctrl._target_layers and ctrl._image_indices:
                k_len = int(attn_weights.shape[-1])
                valid_img = [i for i in ctrl._image_indices if i < k_len]
                if valid_img:
                    idx = torch.tensor(valid_img, dtype=torch.long, device=attn_weights.device)
                    w_fp32 = attn_weights.float()  # (B, H, 1, K)
                    v_fp32 = value_states.float()  # (B, H, K, D)

                    if ctrl._phase == "calib_full":
                        mass = w_fp32[0, :, 0, :].index_select(-1, idx).sum(-1)  # (H,)
                        out_h = torch.matmul(w_fp32, v_fp32)[0, :, 0, :]  # (H, D)
                        ctrl._mass_step0_buf[lid] = mass.detach().cpu().numpy()
                        ctrl._full_out_buf[lid] = out_h.detach().cpu()

                    elif ctrl._phase == "calib_blind":
                        out_h = torch.matmul(w_fp32, v_fp32)[0, :, 0, :]  # (H, D)
                        ctrl._blind_out_buf[lid] = out_h.detach().cpu()

                    elif ctrl._phase == "calib_val":
                        w_img = w_fp32.index_select(-1, idx)  # (B, H, 1, N_img)
                        v_img = v_fp32.index_select(-2, idx)  # (B, H, N_img, D)
                        o_vis = torch.matmul(w_img, v_img)[0, :, 0, :]  # (H, D)
                        o_tot = torch.matmul(w_fp32, v_fp32)[0, :, 0, :]  # (H, D)
                        o_non = o_tot - o_vis
                        n_vis = o_vis.norm(dim=-1)
                        n_non = o_non.norm(dim=-1)
                        evc = n_vis / (n_vis + n_non + 1e-8)
                        mass = w_img[0, :, 0, :].sum(-1)
                        ctrl._val_score_hist.setdefault(lid, []).append(evc.detach().cpu().numpy())
                        ctrl._mass_hist.setdefault(lid, []).append(mass.detach().cpu().numpy())

                    elif ctrl._phase == "calib_raw":
                        mass = w_fp32[0, :, 0, :].index_select(-1, idx).sum(-1)
                        ctrl._mass_hist.setdefault(lid, []).append(mass.detach().cpu().numpy())

                    elif ctrl._phase == "active" and lid in ctrl._head_mask_t:
                        h_mask = ctrl._head_mask_t[lid].to(device=w_fp32.device)  # (1, H, 1)
                        h_tau = ctrl._head_tau_t[lid].to(device=w_fp32.device)  # (1, H, 1)
                        mass = w_fp32.index_select(-1, idx).sum(-1)  # (B, H, 1)
                        need = h_mask & (mass < h_tau) & (mass > 1e-9)
                        ctrl._floor_eval_heads += int(h_mask.sum().item())
                        ctrl._floor_triggered_heads += int(need.sum().item())
                        if bool(need.any().item()):
                            raw_scale = (h_tau * (1.0 - mass)) / (
                                mass.clamp_min(1e-9) * (1.0 - h_tau).clamp_min(1e-6)
                            )
                            scale = torch.where(
                                need,
                                raw_scale.clamp(min=1.0, max=ctrl.max_scale),
                                torch.ones_like(mass),
                            )
                            # Modify only selected heads needing floor; others remain exact.
                            w_mod = w_fp32.clone()
                            w_mod[..., idx] = w_mod[..., idx] * scale.unsqueeze(-1)
                            w_norm = w_mod / w_mod.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            w_fp32 = torch.where(need.unsqueeze(-1), w_norm, w_fp32)
                            attn_weights = w_fp32.to(query.dtype)

            attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = attn_output.transpose(1, 2).contiguous()
            return attn_output, attn_weights

        return custom_eager_forward

    def setup(
        self,
        *,
        engine: Any,
        span_tracker: SpanTracker,
        prefill_len: int,
        prefill_rope_pos: int,
        grid_hw: tuple[int, int] | None,
        past_kv: Any,
    ) -> None:
        self._image_indices = list(span_tracker.regions["image_orig"])
        if self.mode == "baseline" or not self._image_indices:
            return

        self._modules = _resolve_attention_modules(engine.model)
        available = {int(m.layer_idx) for m in self._modules}
        self._target_layers = self.requested_layers & available
        if not self._target_layers:
            # Fallback for tiny unit-test mock models with < 8 layers.
            self._target_layers = set(available)

        holder = self._resolve_eager_patch_target(engine)
        if holder is not None and hasattr(holder, "eager_attention_forward"):
            self._patched_module = holder
            self._orig_eager = holder.eager_attention_forward
            holder.eager_attention_forward = self._make_eager_forward()

        # Register pre-hooks AFTER DiagnosticAttentionTracer so we only upgrade sdpa -> eager
        # on target layers during active/calibration steps and never downgrade tracer's eager.
        for mod in self._modules:
            lid = int(mod.layer_idx)
            self._orig_impls[lid] = getattr(mod.config, "_attn_implementation", "sdpa")

            def _pre_hook(module, args, kwargs, _lid=lid):
                if self._phase == "idle" or _lid not in self._target_layers:
                    return
                hs = kwargs.get("hidden_states", args[0] if args else None)
                single_step = hs is not None and getattr(hs, "ndim", 0) >= 2 and hs.shape[1] == 1
                if single_step:
                    module.config._attn_implementation = "eager"

            self._hooks.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))

    def _finalize_selection(
        self,
        scores_by_layer: dict[int, np.ndarray],
        baseline_mass_by_layer: dict[int, np.ndarray],
        device: Any,
    ) -> None:
        import torch

        masks, bmasses = select_top_visual_heads(
            scores_by_layer,
            baseline_mass_by_layer,
            top_ratio=self.top_ratio,
            min_baseline_mass=self.min_baseline_mass,
        )
        self._head_mask_t.clear()
        self._head_tau_t.clear()
        self._selected_counts.clear()
        self._total_candidate_heads = 0

        for lid, m_arr in masks.items():
            self._total_candidate_heads += int(m_arr.shape[0])
            cnt = int(m_arr.sum())
            self._selected_counts[lid] = cnt
            tau_arr = np.clip(bmasses[lid] * self.gamma, 0.0, 0.99)
            self._head_mask_t[lid] = torch.tensor(m_arr, dtype=torch.bool, device=device).view(1, -1, 1)
            self._head_tau_t[lid] = torch.tensor(tau_arr, dtype=torch.float32, device=device).view(1, -1, 1)
        self._calibrated = True
        self._phase = "active"

    def on_before_step(
        self,
        *,
        step: int,
        in_think: bool,
        is_think_end_candidate: bool,
        kv_len: int,
        cur_rope: float,
        past_kv: Any,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> tuple[int, float, list[dict[str, Any]]]:
        if self.mode == "baseline" or not self._image_indices:
            self._phase = "idle"
            return kv_len, cur_rope, []

        if self._calibrated:
            self._phase = "active"
            return kv_len, cur_rope, []

        if self.mode == "causal_delta":
            self._phase = "calib_full" if step == 0 else "idle"
        elif self.mode == "value_norm":
            if self.calib_start_step <= step < self.calib_start_step + self.calib_steps:
                self._phase = "calib_val"
            else:
                self._phase = "idle"
        elif self.mode == "raw_mass":
            if step < self.raw_calib_steps:
                self._phase = "calib_raw"
            else:
                self._phase = "idle"
        return kv_len, cur_rope, []

    def on_after_forward(
        self,
        *,
        step: int,
        in_think: bool,
        tok_embeds: Any,
        pos_ids: Any,
        logits_full: Any,
        past_kv: Any,
        kv_len_before: int,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> Any:
        if self.mode == "baseline" or self._calibrated or not self._image_indices:
            return logits_full

        if self.mode == "causal_delta" and step == 0:
            # Run 1 non-mutating blind pass with image_orig masked out to compute causal head shift.
            blind_mask = build_4d_additive_mask(
                kv_len_before + 1,
                device=tok_embeds.device,
                dtype=tok_embeds.dtype,
                masked_indices=self._image_indices,
            )
            ro_cache = make_readonly_cache_view(past_kv, visible_len=kv_len_before)
            self._phase = "calib_blind"
            prev_tracer_state = engine.set_tracer_capture(False)
            try:
                engine._forward_lm_chunk(
                    inputs_embeds=tok_embeds,
                    position_ids=pos_ids,
                    past_key_values=ro_cache,
                    kv_len=kv_len_before,
                    attention_mask_override=blind_mask,
                    use_cache=False,
                )
            finally:
                engine.set_tracer_capture(prev_tracer_state)

            scores: dict[int, np.ndarray] = {}
            bmasses: dict[int, np.ndarray] = {}
            for lid, o_full in self._full_out_buf.items():
                if lid not in self._blind_out_buf or lid not in self._mass_step0_buf:
                    continue
                o_blind = self._blind_out_buf[lid]
                delta = (o_full - o_blind).norm(dim=-1)
                denom = o_full.norm(dim=-1) + 1e-8
                scores[lid] = (delta / denom).numpy()
                bmasses[lid] = self._mass_step0_buf[lid]
            self._finalize_selection(scores, bmasses, device=tok_embeds.device)
            self._full_out_buf.clear()
            self._blind_out_buf.clear()

        elif self.mode == "value_norm" and step == self.calib_start_step + self.calib_steps - 1:
            scores = {
                lid: np.median(np.stack(hist, axis=0), axis=0)
                for lid, hist in self._val_score_hist.items()
                if hist
            }
            bmasses = {
                lid: np.median(np.stack(hist, axis=0), axis=0)
                for lid, hist in self._mass_hist.items()
                if hist
            }
            self._finalize_selection(scores, bmasses, device=tok_embeds.device)
            self._val_score_hist.clear()
            self._mass_hist.clear()

        elif self.mode == "raw_mass" and step == self.raw_calib_steps - 1:
            bmasses = {
                lid: np.mean(np.stack(hist, axis=0), axis=0)
                for lid, hist in self._mass_hist.items()
                if hist
            }
            self._finalize_selection(bmasses, bmasses, device=tok_embeds.device)
            self._mass_hist.clear()

        return logits_full

    def extra_metrics(self) -> dict[str, Any]:
        selected_total = sum(self._selected_counts.values())
        return {
            "head_select_mode": self.mode,
            "head_floor_reverse_input": self.reverse_input,
            "head_top_ratio": self.top_ratio,
            "head_relative_gamma": self.gamma,
            "head_calibrated": self._calibrated,
            "head_selected_count": selected_total,
            "head_candidate_count": self._total_candidate_heads,
            "head_floor_triggered_frac": (
                round(self._floor_triggered_heads / self._floor_eval_heads, 4)
                if self._floor_eval_heads > 0 else 0.0
            ),
        }

    def cleanup(self) -> None:
        self._phase = "idle"
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._patched_module is not None and self._orig_eager is not None:
            self._patched_module.eager_attention_forward = self._orig_eager
            self._patched_module = None
            self._orig_eager = None
        for mod in self._modules:
            lid = int(mod.layer_idx)
            if lid in self._orig_impls:
                mod.config._attn_implementation = self._orig_impls[lid]
        self._orig_impls.clear()


# --------------------------------------------------------------------------- M3: StreamingLLM Hard Window & Soft Bias

class CotWindowController(BaseIntervention):
    """M3: StreamingLLM-style CoT windowing.

    - ``hard`` mode: keeps ``Prefill (System + Image + Question + <think>)`` and the first
      ``sink_tokens`` (default 4) generated decode tokens anchored at their original positions,
      evicts older intermediate CoT tokens beyond window ``W``, and re-applies contiguous
      Pre-RoPE positions ``[p0 + S, ..., p0 + S + W - 1]`` to the sliding CoT window.
    - ``soft`` mode: keeps all KV entries intact, leaves Prefill + Decode Sink + recent ``W``
      tokens at ``0.0`` bias, and adds fixed ``soft_bias`` (default ``-1.0``) to the
      pre-softmax logits of older ``cot_think`` tokens.
    """

    def __init__(
        self,
        *,
        condition: str,
        kind: str,
        window: int | None,
        sink_tokens: int = 4,
        soft_bias: float = -1.0,
    ) -> None:
        self.name = condition
        self.kind = kind  # baseline | hard | soft
        self.window = window
        self.sink_tokens = int(sink_tokens)
        self.soft_bias = float(soft_bias)

        self._prefill_len: int = 0
        self._p0: float = 0.0
        self._rotary_emb: Any = None
        self._k_norm_hooks: list[Any] = []
        self._step_pre_keys: dict[int, Any] = {}
        self._window_pre_keys: dict[int, list[Any]] = {}
        self._has_k_norm: bool = False
        self._evictions: int = 0
        self._soft_biased_steps: int = 0
        self._last_step_pos: float = 0.0

    def setup(
        self,
        *,
        engine: Any,
        span_tracker: SpanTracker,
        prefill_len: int,
        prefill_rope_pos: int,
        grid_hw: tuple[int, int] | None,
        past_kv: Any,
    ) -> None:
        self._prefill_len = int(prefill_len)
        self._p0 = float(prefill_rope_pos)
        self._rotary_emb = getattr(engine._lang, "rotary_emb", None)
        self._evictions = 0
        self._soft_biased_steps = 0
        self._window_pre_keys.clear()
        self._step_pre_keys.clear()

        if self.kind != "hard":
            return

        # Capture exact Pre-RoPE single-token keys directly from attn.k_norm when available.
        modules = _resolve_attention_modules(engine.model)
        attached = 0
        for mod in modules:
            lid = int(mod.layer_idx)
            k_norm = getattr(mod, "k_norm", None)
            if k_norm is not None:
                def _k_norm_hook(module, args, out, _lid=lid):
                    # out shape: (B, q_len, H_kv, D) -> store (B, H_kv, 1, D) fp32 on single-token decode.
                    if out is not None and out.ndim == 4 and out.shape[1] == 1:
                        self._step_pre_keys[_lid] = out.transpose(1, 2).detach().float()

                self._k_norm_hooks.append(k_norm.register_forward_hook(_k_norm_hook))
                attached += 1
        self._has_k_norm = attached == len(modules) and attached > 0

    def _window_len(self) -> int:
        if not self._window_pre_keys:
            return 0
        first_lid = next(iter(self._window_pre_keys))
        return len(self._window_pre_keys[first_lid])

    def on_before_step(
        self,
        *,
        step: int,
        in_think: bool,
        is_think_end_candidate: bool,
        kv_len: int,
        cur_rope: float,
        past_kv: Any,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> tuple[int, float, list[dict[str, Any]]]:
        if self.kind != "hard" or self.window is None:
            return kv_len, cur_rope, []

        self._step_pre_keys.clear()
        w = int(self.window)
        if step < self.sink_tokens or self._window_len() < w:
            return kv_len, cur_rope, []

        # Window is full (len == W): evict the oldest non-sink CoT slot right after Prefill + Sink,
        # then re-apply contiguous Pre-RoPE positions [p0 + S, ..., p0 + S + W - 2] to the W - 1
        # retained window keys so the incoming token lands cleanly at p0 + S + W - 1.
        import torch

        drop_idx = self._prefill_len + self.sink_tokens
        evict_cache_index(past_kv, drop_idx)
        evict_span_tracker_index(span_tracker, drop_idx)
        new_kv_len = kv_len - 1

        n_layers = cache_num_layers(past_kv)
        for lid in range(n_layers):
            if lid in self._window_pre_keys and self._window_pre_keys[lid]:
                self._window_pre_keys[lid].pop(0)

        retained = self._window_len()
        if retained > 0 and self._rotary_emb is not None:
            target_pos = make_contiguous_1d_mrope_positions(
                self._p0 + self.sink_tokens,
                retained,
                as_float=False,
                device=engine.device,
            )
            win_start = self._prefill_len + self.sink_tokens
            win_end = win_start + retained
            for lid in range(n_layers):
                pre_list = self._window_pre_keys.get(lid)
                if not pre_list:
                    continue
                k_cache, v_cache = get_layer_kv(past_kv, lid)
                if k_cache is None:
                    continue
                pre_cat = torch.cat(pre_list, dim=-2).to(device=k_cache.device)  # (1, H_kv, retained, D)
                rot_k = rotate_keys_with_mrope(self._rotary_emb, pre_cat, target_pos).to(dtype=k_cache.dtype)
                new_k = k_cache.clone()
                new_k[:, :, win_start:win_end, :] = rot_k
                set_layer_kv(past_kv, lid, new_k, v_cache)

        self._evictions += 1
        pinned_pos = self._p0 + self.sink_tokens + retained
        return new_kv_len, pinned_pos, []

    def get_step_position_ids(
        self,
        *,
        step: int,
        in_think: bool,
        cur_rope: float,
        device: Any,
    ) -> Any:
        if self.kind == "hard" and self.window is not None and step >= self.sink_tokens:
            pos_val = self._p0 + self.sink_tokens + self._window_len()
        else:
            pos_val = cur_rope
        self._last_step_pos = float(pos_val)
        return make_contiguous_1d_mrope_positions(pos_val, 1, device=device)

    def get_step_attention_mask(
        self,
        *,
        step: int,
        in_think: bool,
        total_len: int,
        span_tracker: SpanTracker,
        device: Any,
        dtype: Any,
    ) -> Any | None:
        if self.kind != "soft" or self.window is None or self.soft_bias == 0.0:
            return None

        sink_end = self._prefill_len + self.sink_tokens
        recent_start = max(sink_end, total_len - int(self.window))
        penalized = [
            idx
            for idx in span_tracker.regions["cot_think"]
            if sink_end <= idx < recent_start
        ]
        if not penalized:
            return None
        self._soft_biased_steps += 1
        return build_4d_additive_mask(
            total_len,
            device=device,
            dtype=dtype,
            bias_indices=penalized,
            bias_value=self.soft_bias,
        )

    def on_after_forward(
        self,
        *,
        step: int,
        in_think: bool,
        tok_embeds: Any,
        pos_ids: Any,
        logits_full: Any,
        past_kv: Any,
        kv_len_before: int,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> Any:
        if self.kind != "hard" or self.window is None or step < self.sink_tokens:
            return logits_full

        n_layers = cache_num_layers(past_kv)
        for lid in range(n_layers):
            if self._has_k_norm and lid in self._step_pre_keys:
                k_pre = self._step_pre_keys[lid]
            else:
                # Exact fp32 inverse-RoPE fallback for models/mocks without k_norm.
                k_cache, _ = get_layer_kv(past_kv, lid)
                if k_cache is None:
                    continue
                k_last = k_cache[:, :, -1:, :].detach().float()
                if self._rotary_emb is not None:
                    neg_pos = make_contiguous_1d_mrope_positions(
                        -self._last_step_pos, 1, as_float=True, device=k_last.device
                    )
                    k_pre = rotate_keys_with_mrope(self._rotary_emb, k_last, neg_pos)
                else:
                    k_pre = k_last
            self._window_pre_keys.setdefault(lid, []).append(k_pre)
        return logits_full

    def advance_rope(self, *, step: int, in_think: bool, cur_rope: float) -> float:
        if self.kind == "hard" and self.window is not None and step >= self.sink_tokens:
            return self._p0 + self.sink_tokens + self._window_len()
        return cur_rope + 1.0

    def extra_metrics(self) -> dict[str, Any]:
        return {
            "cot_window_kind": self.kind,
            "cot_window_size": self.window,
            "cot_sink_tokens": self.sink_tokens,
            "cot_soft_bias": self.soft_bias if self.kind == "soft" else 0.0,
            "cot_evictions": self._evictions,
            "cot_soft_biased_steps": self._soft_biased_steps,
        }

    def cleanup(self) -> None:
        for h in self._k_norm_hooks:
            h.remove()
        self._k_norm_hooks.clear()
        self._step_pre_keys.clear()
        self._window_pre_keys.clear()


# --------------------------------------------------------------------------- M4: MRoPE Control (4A & 4B)

class MRoPEController(BaseIntervention):
    """M4: MRoPE position scaling (4A) and in-place image Key rotation refresh (4B).

    - ``scale_all``  : advances ``(T, H, W)`` by ``delta`` (default ``0.25``) during ``<think>``.
    - ``scale_t``    : advances ``T`` by ``delta`` (default ``0.25``) while ``H, W`` stay ``+1.0``.
    - ``refresh_img``: every ``interval`` (default ``256``) ``<think>`` tokens (plus a
      ``pre-</think>`` fallback if 0 refreshes occurred), rotates cached ``image_orig`` Keys
      in-place so the image anchor lands at ``cur_rope - grid_span - offset`` (default ``offset=16``)
      while strictly preserving internal 2D ``(h, w)`` patch geometry.
    """

    def __init__(
        self,
        *,
        condition: str,
        kind: str,
        delta: float = 0.25,
        scale_think_only: bool = True,
        refresh_interval: int = 256,
        refresh_offset: int = 16,
        refresh_on_think_end_if_none: bool = True,
        max_refreshes: int = 16,
    ) -> None:
        self.name = condition
        self.kind = kind  # baseline | scale_all | scale_t | refresh_img
        self.delta = float(delta)
        self.scale_think_only = bool(scale_think_only)
        self.refresh_interval = int(refresh_interval)
        self.refresh_offset = int(refresh_offset)
        self.refresh_on_think_end_if_none = bool(refresh_on_think_end_if_none)
        self.max_refreshes = int(max_refreshes)

        self._pos_t: float = 0.0
        self._pos_h: float = 0.0
        self._pos_w: float = 0.0

        # 4B state
        self._rotary_emb: Any = None
        self._img_indices: list[int] = []
        self._orig_img_anchor: float = 0.0
        self._grid_span: int = 1
        self._orig_img_keys: dict[int, Any] = {}
        self._refreshes_done: int = 0
        self._tokens_since_refresh: int = 0
        self._refresh_events: list[dict[str, Any]] = []

    def setup(
        self,
        *,
        engine: Any,
        span_tracker: SpanTracker,
        prefill_len: int,
        prefill_rope_pos: int,
        grid_hw: tuple[int, int] | None,
        past_kv: Any,
    ) -> None:
        p0 = float(prefill_rope_pos)
        self._pos_t = p0
        self._pos_h = p0
        self._pos_w = p0

        self._rotary_emb = getattr(engine._lang, "rotary_emb", None)
        self._img_indices = list(span_tracker.regions["image_orig"])
        self._orig_img_anchor = float(self._img_indices[0]) if self._img_indices else 0.0
        self._grid_span = max(grid_hw) if grid_hw else max(1, len(self._img_indices))
        self._orig_img_keys.clear()
        self._refreshes_done = 0
        self._tokens_since_refresh = 0
        self._refresh_events.clear()

        if self.kind == "refresh_img" and self._img_indices and past_kv is not None:
            # Snapshot initial fp32 image keys so repeated refreshes incur zero bf16 drift.
            n_layers = cache_num_layers(past_kv)
            for lid in range(n_layers):
                k_cache, _ = get_layer_kv(past_kv, lid)
                if k_cache is None:
                    continue
                self._orig_img_keys[lid] = k_cache[:, :, self._img_indices, :].detach().float().clone()

    def _apply_inplace_refresh(
        self,
        *,
        step: int,
        trigger: str,
        cur_rope: float,
        past_kv: Any,
        device: Any,
    ) -> dict[str, Any] | None:
        import torch

        if not self._img_indices or not self._orig_img_keys or self._rotary_emb is None:
            return None
        target_anchor = float(cur_rope) - float(self._grid_span) - float(self.refresh_offset)
        shift_delta = target_anchor - self._orig_img_anchor
        if shift_delta <= 0.0:
            return None

        shift_pos = torch.full((3, 1, 1), shift_delta, dtype=torch.float32, device=device)
        n_layers = cache_num_layers(past_kv)
        for lid in range(n_layers):
            orig_k = self._orig_img_keys.get(lid)
            if orig_k is None:
                continue
            k_cache, v_cache = get_layer_kv(past_kv, lid)
            if k_cache is None:
                continue
            shifted_k = rotate_keys_with_mrope(
                self._rotary_emb, orig_k.to(device=k_cache.device), shift_pos
            ).to(dtype=k_cache.dtype)
            new_k = k_cache.clone()
            new_k[:, :, self._img_indices, :] = shifted_k
            set_layer_kv(past_kv, lid, new_k, v_cache)

        ev = {
            "injection_idx": self._refreshes_done,
            "step": int(step),
            "mode": "mrope_img_refresh",
            "trigger": trigger,
            "target_anchor": round(target_anchor, 3),
            "shift_delta": round(shift_delta, 3),
            "grid_span": int(self._grid_span),
            "image_tokens": len(self._img_indices),
            "chunk_len": 0,
        }
        self._refreshes_done += 1
        self._tokens_since_refresh = 0
        self._refresh_events.append(ev)
        return ev

    def on_before_step(
        self,
        *,
        step: int,
        in_think: bool,
        is_think_end_candidate: bool,
        kv_len: int,
        cur_rope: float,
        past_kv: Any,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> tuple[int, float, list[dict[str, Any]]]:
        if self.kind != "refresh_img" or not in_think:
            return kv_len, cur_rope, []
        if self._refreshes_done >= self.max_refreshes:
            return kv_len, cur_rope, []

        events: list[dict[str, Any]] = []
        # 1) Pre-</think> fallback refresh if no interval refresh has fired yet.
        if (
            self.refresh_on_think_end_if_none
            and self._refreshes_done == 0
            and is_think_end_candidate
        ):
            ev = self._apply_inplace_refresh(
                step=step,
                trigger="think_end_fallback",
                cur_rope=cur_rope,
                past_kv=past_kv,
                device=engine.device,
            )
            if ev is not None:
                events.append(ev)
            return kv_len, cur_rope, events

        # 2) Periodic interval refresh (every N tokens inside <think>).
        if self._tokens_since_refresh >= self.refresh_interval:
            ev = self._apply_inplace_refresh(
                step=step,
                trigger="interval",
                cur_rope=cur_rope,
                past_kv=past_kv,
                device=engine.device,
            )
            if ev is not None:
                events.append(ev)
        return kv_len, cur_rope, events

    def get_step_position_ids(
        self,
        *,
        step: int,
        in_think: bool,
        cur_rope: float,
        device: Any,
    ) -> Any:
        if self.kind in ("scale_all", "scale_t"):
            return make_3axis_mrope_positions(
                self._pos_t, self._pos_h, self._pos_w, as_float=True, device=device
            )
        return make_contiguous_1d_mrope_positions(cur_rope, 1, device=device)

    def advance_rope(self, *, step: int, in_think: bool, cur_rope: float) -> float:
        if self.kind == "refresh_img":
            if in_think:
                self._tokens_since_refresh += 1
            return cur_rope + 1.0

        active = in_think or not self.scale_think_only
        if self.kind == "scale_all":
            inc = self.delta if active else 1.0
            self._pos_t += inc
            self._pos_h += inc
            self._pos_w += inc
            return self._pos_t
        if self.kind == "scale_t":
            self._pos_t += self.delta if active else 1.0
            self._pos_h += 1.0
            self._pos_w += 1.0
            return self._pos_h
        return cur_rope + 1.0

    def extra_metrics(self) -> dict[str, Any]:
        return {
            "mrope_kind": self.kind,
            "mrope_delta": self.delta if self.kind in ("scale_all", "scale_t") else 1.0,
            "mrope_refresh_interval": self.refresh_interval if self.kind == "refresh_img" else None,
            "mrope_refresh_offset": self.refresh_offset if self.kind == "refresh_img" else None,
            "mrope_refreshes_done": self._refreshes_done,
            "mrope_final_pos_thw": [round(self._pos_t, 3), round(self._pos_h, 3), round(self._pos_w, 3)],
        }

    def cleanup(self) -> None:
        self._orig_img_keys.clear()


# --------------------------------------------------------------------------- M5: KV-Masked VCD

def apply_vcd_safety_valve(
    logits_full: Any,
    logits_blind: Any,
    *,
    alpha: float,
    beta: float,
) -> Any:
    """Apply contrastive decoding ``(1 + alpha)*z_full - alpha*z_blind`` with plausibility cutoff ``beta``."""
    import torch

    zf = logits_full.float()
    zb = logits_blind.float()
    probs = torch.softmax(zf, dim=-1)
    cutoff = float(beta) * probs.max(dim=-1, keepdim=True).values
    guided = (1.0 + float(alpha)) * zf - float(alpha) * zb
    return torch.where(probs >= cutoff, guided, torch.full_like(guided, float("-inf")))


class KvMaskedVCDController(BaseIntervention):
    """M5: Visual Contrastive Decoding via shared read-only KV cache with image columns masked.

    Features:
      - Zero cache mutation via :func:`make_readonly_cache_view`.
      - Standard Adaptive Plausibility Constraint (safety valve ``beta = 0.1``).
      - Mathematically lossless singleton shortcut: when ``max(p_full) > 1 / (1 + beta)``,
        only the argmax token can satisfy ``p(v) >= beta * max(p_full)``, so the blind pass
        is skipped with bit-identical candidate survival.
    """

    def __init__(
        self,
        *,
        condition: str,
        alpha: float = 0.5,
        beta: float = 0.1,
        lossless_skip: bool = True,
        entropy_threshold: float = 0.5,
    ) -> None:
        self.name = condition
        self.condition = condition
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.lossless_skip = bool(lossless_skip)
        self.entropy_threshold = float(entropy_threshold)

        self._image_indices: list[int] = []
        self._applied_steps: int = 0
        self._skipped_singleton_steps: int = 0
        self._skipped_gate_steps: int = 0
        self._flip_argmax_steps: int = 0

    def setup(
        self,
        *,
        engine: Any,
        span_tracker: SpanTracker,
        prefill_len: int,
        prefill_rope_pos: int,
        grid_hw: tuple[int, int] | None,
        past_kv: Any,
    ) -> None:
        self._image_indices = list(span_tracker.regions["image_orig"])
        self._applied_steps = 0
        self._skipped_singleton_steps = 0
        self._skipped_gate_steps = 0
        self._flip_argmax_steps = 0

    def on_after_forward(
        self,
        *,
        step: int,
        in_think: bool,
        tok_embeds: Any,
        pos_ids: Any,
        logits_full: Any,
        past_kv: Any,
        kv_len_before: int,
        span_tracker: SpanTracker,
        engine: Any,
    ) -> Any:
        import torch

        if self.condition == "baseline" or self.alpha <= 0.0 or not self._image_indices:
            return logits_full

        if self.condition == "vcd_answer_only" and in_think:
            self._skipped_gate_steps += 1
            return logits_full

        zf = logits_full.float()
        probs = torch.softmax(zf, dim=-1)

        if self.condition == "vcd_high_entropy":
            entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)).item())
            if entropy < self.entropy_threshold:
                self._skipped_gate_steps += 1
                return logits_full

        max_prob = float(probs.max().item())
        if self.lossless_skip and self.beta > 0.0 and max_prob > (1.0 / (1.0 + self.beta)):
            self._skipped_singleton_steps += 1
            # Preserve exact plausibility-truncated distribution (singleton argmax survives).
            cutoff = self.beta * probs.max(dim=-1, keepdim=True).values
            return torch.where(probs >= cutoff, zf, torch.full_like(zf, float("-inf")))

        blind_mask = build_4d_additive_mask(
            kv_len_before + 1,
            device=tok_embeds.device,
            dtype=tok_embeds.dtype,
            masked_indices=self._image_indices,
        )
        ro_cache = make_readonly_cache_view(past_kv, visible_len=kv_len_before)
        prev_tracer_state = engine.set_tracer_capture(False)
        try:
            logits_blind, _ = engine._forward_lm_chunk(
                inputs_embeds=tok_embeds,
                position_ids=pos_ids,
                past_key_values=ro_cache,
                kv_len=kv_len_before,
                attention_mask_override=blind_mask,
                use_cache=False,
            )
        finally:
            engine.set_tracer_capture(prev_tracer_state)

        guided = apply_vcd_safety_valve(
            logits_full, logits_blind, alpha=self.alpha, beta=self.beta
        )
        self._applied_steps += 1
        if int(torch.argmax(zf, dim=-1).item()) != int(torch.argmax(guided, dim=-1).item()):
            self._flip_argmax_steps += 1
        return guided

    def extra_metrics(self) -> dict[str, Any]:
        total = self._applied_steps + self._skipped_singleton_steps + self._skipped_gate_steps
        return {
            "vcd_condition": self.condition,
            "vcd_alpha": self.alpha,
            "vcd_beta": self.beta,
            "vcd_applied_steps": self._applied_steps,
            "vcd_skipped_singleton_steps": self._skipped_singleton_steps,
            "vcd_skipped_gate_steps": self._skipped_gate_steps,
            "vcd_flip_argmax_steps": self._flip_argmax_steps,
            "vcd_applied_frac": round(self._applied_steps / total, 4) if total > 0 else 0.0,
        }
