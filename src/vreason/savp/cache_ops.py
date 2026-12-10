"""Atomic KV rollback, MAD Value-norm Visual Sink purification, and 3D M-RoPE re-anchoring.

Addresses three core mechanical pitfalls in SAVP-CoT:
  1. Pitfall #2 (``Qwen3-VL`` ``k_norm`` trap + sparse coordinates + ``<BOS>`` protection):
     Identifies Visual Sinks via Value L2 norms ``||V||_2`` (``v_proj`` has no RMSNorm) plus
     optional input-embedding peak norms gated by low external saliency, using parameter-free
     median/MAD outlier detection. Never touches token 0 (``<BOS>``).
  2. Pitfall #4 (Atomic Context Reset):
     ``AnchorCheckpoint`` snapshots ``(kv_len, cur_rope, generated_ids_len, pending_ids,
     annotated_parts_len, span_tracker)`` at clean sentence boundaries and verifies
     ``cache_seq_len(past_kv) == span_tracker.total_len`` on every mutation.
  3. Stage-4 Homomorphic 3D M-RoPE Re-Anchoring:
     Shifts stored fp32 visual pool Keys by uniform scalar 3D offsets ``(Delta, Delta, Delta)``
     so sparse Sink-pruned pools preserve exact internal 2D ``(h, w)`` relative geometry with
     zero new KV tokens and zero bf16 rounding drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..diagnostics.attention import REGION_NAMES, SpanTracker
from ..naive.cache_utils import (
    cache_num_layers,
    cache_seq_len,
    get_layer_kv,
    rotate_keys_with_mrope,
    set_layer_kv,
)


# --------------------------------------------------------------------------- Span & KV invariants

def clone_span_tracker(st: SpanTracker) -> SpanTracker:
    return SpanTracker(
        total_len=int(st.total_len),
        regions={name: list(st.regions.get(name, [])) for name in REGION_NAMES},
        image_orig_runs=[list(r) for r in st.image_orig_runs],
        injected_image_runs=[list(r) for r in st.injected_image_runs],
    )


def verify_cache_span_invariant(cache: Any, span_tracker: SpanTracker) -> None:
    """Hard assertion ensuring KV cache sequence length matches SpanTracker exactly."""
    span_tracker.verify_partition()
    if cache is None:
        return
    kv_len = cache_seq_len(cache)
    if kv_len != span_tracker.total_len:
        raise AssertionError(
            f"KV cache length ({kv_len}) != SpanTracker.total_len ({span_tracker.total_len})"
        )


def truncate_cache(cache: Any, keep_len: int) -> None:
    """Truncate every layer of ``cache`` back to ``[0 : keep_len)`` in-place."""
    if cache is None:
        return
    n_layers = cache_num_layers(cache)
    for lid in range(n_layers):
        k, v = get_layer_kv(cache, lid)
        if k is None or v is None:
            continue
        if int(k.shape[-2]) > keep_len:
            set_layer_kv(
                cache,
                lid,
                k[:, :, :keep_len, :].contiguous(),
                v[:, :, :keep_len, :].contiguous(),
            )
    if hasattr(cache, "_seen_tokens") and isinstance(cache._seen_tokens, int):
        cache._seen_tokens = int(keep_len)


@dataclass
class AnchorCheckpoint:
    step: int
    kv_len: int
    cur_rope: float
    generated_ids_len: int
    pending_ids: list[int]
    annotated_parts_len: int
    span_tracker: SpanTracker


def make_anchor_checkpoint(
    *,
    step: int,
    kv_len: int,
    cur_rope: float,
    generated_ids_len: int,
    pending_ids: list[int],
    annotated_parts_len: int,
    span_tracker: SpanTracker,
) -> AnchorCheckpoint:
    return AnchorCheckpoint(
        step=int(step),
        kv_len=int(kv_len),
        cur_rope=float(cur_rope),
        generated_ids_len=int(generated_ids_len),
        pending_ids=list(pending_ids),
        annotated_parts_len=int(annotated_parts_len),
        span_tracker=clone_span_tracker(span_tracker),
    )


# --------------------------------------------------------------------------- Value-norm Visual Sink filter

def compute_value_norms_from_kv(
    cache: Any,
    kv_indices: list[int],
    layers: tuple[int, ...],
) -> np.ndarray:
    """Compute per-token mean Value L2 norm ``||V||_2`` across ``layers`` directly from KV cache."""
    import torch

    if not kv_indices:
        return np.zeros((0,), dtype=np.float32)
    n_layers = cache_num_layers(cache)
    valid_layers = [lid for lid in layers if 0 <= lid < n_layers]
    if not valid_layers:
        valid_layers = list(range(n_layers))

    norms_accum: np.ndarray | None = None
    count = 0
    for lid in valid_layers:
        _, v = get_layer_kv(cache, lid)
        if v is None:
            continue
        idx_t = torch.tensor(kv_indices, dtype=torch.long, device=v.device)
        v_sel = v[0].index_select(-2, idx_t).float()  # (H_kv, N_img, D)
        per_tok = v_sel.norm(dim=-1).mean(dim=0).detach().cpu().numpy()  # (N_img,)
        norms_accum = per_tok if norms_accum is None else (norms_accum + per_tok)
        count += 1
    if norms_accum is None or count == 0:
        return np.ones((len(kv_indices),), dtype=np.float32)
    return (norms_accum / float(count)).astype(np.float32)


def detect_visual_sinks_mad(
    *,
    value_norms: np.ndarray,
    embed_max_norms: np.ndarray | None = None,
    saliency_flat: np.ndarray | None = None,
    mad_k: float = 2.5,
    max_drop_frac: float = 0.25,
) -> np.ndarray:
    """Detect redundant Visual Sink patches via robust MAD outlier statistics (no fixed drop ratio).

    A patch is flagged as a Visual Sink if:
      1. It lies in low-saliency background (``saliency <= median(saliency)`` when available), AND
      2. Its Value norm is anomalously small (``(med_v - v_i) / mad_v > mad_k``) OR its input
         embedding peak activation is anomalously huge (``(a_i - med_a) / mad_a - 0.5 > mad_k``).
    Capped at ``max_drop_frac`` so dense OCR/diagram images remain safe.
    """
    n = int(len(value_norms))
    if n <= 4 or max_drop_frac <= 0.0:
        return np.zeros((n,), dtype=bool)

    v = np.asarray(value_norms, dtype=np.float64)
    med_v = float(np.median(v))
    mad_v = max(1.4826 * float(np.median(np.abs(v - med_v))), 1e-6)
    z_low_v = (med_v - v) / mad_v

    outlier_score = z_low_v
    if embed_max_norms is not None and len(embed_max_norms) == n:
        a = np.asarray(embed_max_norms, dtype=np.float64)
        med_a = float(np.median(a))
        mad_a = max(1.4826 * float(np.median(np.abs(a - med_a))), 1e-6)
        z_act = (a - med_a) / mad_a
        outlier_score = np.maximum(z_low_v, z_act - 0.5)

    eligible = np.ones((n,), dtype=bool)
    if saliency_flat is not None and len(saliency_flat) == n:
        sal = np.asarray(saliency_flat, dtype=np.float64)
        eligible = sal <= float(np.median(sal))

    mask = eligible & (outlier_score > float(mad_k))
    max_keep_drop = max(0, int(n * float(max_drop_frac)))
    if int(mask.sum()) > max_keep_drop:
        masked_scores = np.where(mask, outlier_score, -1e9)
        top_idx = np.argsort(masked_scores)[::-1][:max_keep_drop]
        new_mask = np.zeros((n,), dtype=bool)
        new_mask[top_idx] = True
        mask = new_mask
    return mask


def compact_cache_and_spans(
    cache: Any,
    span_tracker: SpanTracker,
    drop_abs_indices: list[int],
) -> dict[int, int]:
    """Physically remove ``drop_abs_indices`` from ``cache`` and ``span_tracker`` atomically.

    Never removes index ``0`` (``<BOS>`` protection). Returns ``old_to_new`` index mapping.
    """
    total_len = int(span_tracker.total_len)
    drop_set = {int(i) for i in drop_abs_indices if 1 <= int(i) < total_len}
    if not drop_set:
        return {i: i for i in range(total_len)}

    keep_list = [i for i in range(total_len) if i not in drop_set]
    old_to_new = {old: new for new, old in enumerate(keep_list)}

    if cache is not None:
        import torch

        n_layers = cache_num_layers(cache)
        for lid in range(n_layers):
            k, v = get_layer_kv(cache, lid)
            if k is None or v is None:
                continue
            keep_t = torch.tensor(keep_list, dtype=torch.long, device=k.device)
            new_k = k.index_select(-2, keep_t).contiguous()
            new_v = v.index_select(-2, keep_t).contiguous()
            set_layer_kv(cache, lid, new_k, new_v)
        if hasattr(cache, "_seen_tokens") and isinstance(cache._seen_tokens, int):
            cache._seen_tokens = len(keep_list)

    for name in REGION_NAMES:
        span_tracker.regions[name] = [
            old_to_new[i] for i in span_tracker.regions.get(name, []) if i in old_to_new
        ]
    span_tracker.image_orig_runs = [
        [old_to_new[i] for i in run if i in old_to_new]
        for run in span_tracker.image_orig_runs
    ]
    span_tracker.image_orig_runs = [r for r in span_tracker.image_orig_runs if r]
    span_tracker.injected_image_runs = [
        [old_to_new[i] for i in run if i in old_to_new]
        for run in span_tracker.injected_image_runs
    ]
    span_tracker.injected_image_runs = [r for r in span_tracker.injected_image_runs if r]
    span_tracker.total_len = len(keep_list)

    verify_cache_span_invariant(cache, span_tracker)
    return old_to_new


# --------------------------------------------------------------------------- Stage-4 Key snapshots & 3D M-RoPE re-anchoring

def snapshot_run_keys_fp32(cache: Any, kv_indices: list[int]) -> dict[int, Any]:
    """Capture fp32 Key snapshot for ``kv_indices`` across every layer (zero bf16 drift)."""
    import torch

    out: dict[int, Any] = {}
    if cache is None or not kv_indices:
        return out
    n_layers = cache_num_layers(cache)
    for lid in range(n_layers):
        k, _ = get_layer_kv(cache, lid)
        if k is None:
            continue
        idx_t = torch.tensor(kv_indices, dtype=torch.long, device=k.device)
        out[lid] = k.index_select(-2, idx_t).detach().float().clone()
    return out


@dataclass
class ReanchorRunSpec:
    kv_indices: list[int]
    fp32_keys_by_layer: dict[int, Any]
    orig_anchor_pos: float
    span_3d: int


def reanchor_visual_runs_3d_mrope(
    *,
    rotary_emb: Any,
    cache: Any,
    runs: list[ReanchorRunSpec],
    cur_rope: float,
    reanchor_offset: int,
    device: Any,
) -> dict[str, Any]:
    """Shift active visual pool Keys in-place via homomorphic scalar 3D M-RoPE offsets.

    Places all active visual runs contiguously just before ``cur_rope - reanchor_offset``,
    preserving exact internal 2D ``(h, w)`` patch geometry even after sparse Sink pruning,
    with zero new KV tokens added.
    """
    import torch

    if cache is None or rotary_emb is None or not runs:
        return {"reanchored_runs": 0, "tokens_shifted": 0}

    total_span = sum(max(1, int(r.span_3d)) for r in runs)
    cursor = float(cur_rope) - float(reanchor_offset) - float(total_span)
    n_layers = cache_num_layers(cache)

    reanchored_runs = 0
    tokens_shifted = 0
    max_shift = 0.0

    for run in runs:
        target_anchor = cursor
        cursor += float(max(1, int(run.span_3d)))
        shift_delta = target_anchor - float(run.orig_anchor_pos)
        if shift_delta <= 0.0 or not run.kv_indices or not run.fp32_keys_by_layer:
            continue

        shift_pos = torch.full((3, 1, 1), shift_delta, dtype=torch.float32, device=device)
        for lid in range(n_layers):
            orig_k = run.fp32_keys_by_layer.get(lid)
            if orig_k is None:
                continue
            k_cache, v_cache = get_layer_kv(cache, lid)
            if k_cache is None:
                continue
            shifted_k = rotate_keys_with_mrope(
                rotary_emb, orig_k.to(device=k_cache.device), shift_pos
            ).to(dtype=k_cache.dtype)
            new_k = k_cache.clone()
            idx_t = torch.tensor(run.kv_indices, dtype=torch.long, device=k_cache.device)
            new_k[:, :, idx_t, :] = shifted_k
            set_layer_kv(cache, lid, new_k, v_cache)

        reanchored_runs += 1
        tokens_shifted += len(run.kv_indices)
        max_shift = max(max_shift, shift_delta)

    return {
        "reanchored_runs": reanchored_runs,
        "tokens_shifted": tokens_shifted,
        "max_shift_delta": round(max_shift, 3),
    }
