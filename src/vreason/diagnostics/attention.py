"""Multi-depth (shallow/mid/deep) region-wise & 2D spatial attention tracing (Exp 9).

Key design points:
  1. Disjoint semantic span partitioning over the entire KV sequence:
     ``system``, ``image_orig``, ``question``, ``template``, ``cot_think``,
     ``cot_answer``, ``injected_image``, ``injected_other``.
     Their masses sum to ``1.0`` at every sampled decode step.
  2. Strict all-head averaging (fixes the head-0-only sampling in legacy hooks).
  3. On-demand eager attention: only flips ``_attn_implementation = "eager"``
     on the selected shallow/mid/deep layers during sampled steps (all other
     steps and layers stay on fast ``sdpa``).
  4. 2D spatial restoration: maps 1D ``<|image_pad|>`` attention vectors back
     to the ViT merged grid ``(H_m, W_m)`` in ``float16`` for overlay onto the
     original RGB image.
  5. Reusable question-conditioned self-attention saliency extractor for Exp 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

REGION_NAMES: tuple[str, ...] = (
    "system",
    "image_orig",
    "question",
    "template",
    "cot_think",
    "cot_answer",
    "injected_image",
    "injected_other",
)

DEPTH_BANDS: tuple[str, ...] = ("shallow", "mid", "deep")


def _find_contiguous_runs(indices: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for pos in sorted(indices):
        if not runs or pos != runs[-1][-1] + 1:
            runs.append([pos])
        else:
            runs[-1].append(pos)
    return runs


@dataclass
class SpanTracker:
    """Tracks disjoint semantic token spans across prefill, decoding, and injections."""

    total_len: int
    regions: dict[str, list[int]] = field(default_factory=dict)
    image_orig_runs: list[list[int]] = field(default_factory=list)
    injected_image_runs: list[list[int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in REGION_NAMES:
            self.regions.setdefault(name, [])

    @classmethod
    def from_prompt_ids(
        cls,
        input_ids: list[int],
        *,
        image_token_id: int = 151655,
        vision_start_id: int | None = 151652,
        vision_end_id: int | None = 151653,
        im_start_id: int | None = None,
        im_end_id: int | None = None,
        tokenizer: Any | None = None,
    ) -> SpanTracker:
        """Partition initial prefill ``input_ids`` into disjoint semantic spans.

        Detects Qwen ChatML turns (``<|im_start|>role\\n...<|im_end|>``) when
        ``im_start_id`` / ``im_end_id`` or ``tokenizer`` are provided; falls back
        gracefully to image-vs-question partitioning for custom/mock tokenizers.
        """
        n = len(input_ids)
        if tokenizer is not None:
            if im_start_id is None:
                cid = tokenizer.convert_tokens_to_ids("<|im_start|>")
                im_start_id = cid if isinstance(cid, int) and cid >= 0 else None
            if im_end_id is None:
                cid = tokenizer.convert_tokens_to_ids("<|im_end|>")
                im_end_id = cid if isinstance(cid, int) and cid >= 0 else None
            if vision_start_id is None:
                cid = tokenizer.convert_tokens_to_ids("<|vision_start|>")
                vision_start_id = cid if isinstance(cid, int) and cid >= 0 else None
            if vision_end_id is None:
                cid = tokenizer.convert_tokens_to_ids("<|vision_end|>")
                vision_end_id = cid if isinstance(cid, int) and cid >= 0 else None

        labels: list[str] = ["template"] * n
        vision_delims = {x for x in (vision_start_id, vision_end_id) if x is not None}

        if im_start_id is not None and im_start_id in input_ids:
            starts = [i for i, tid in enumerate(input_ids) if tid == im_start_id]
            for s_idx, start in enumerate(starts):
                next_start = starts[s_idx + 1] if s_idx + 1 < len(starts) else n
                # Locate matching <|im_end|> within this turn, if any.
                end = next_start
                if im_end_id is not None:
                    for j in range(start + 1, next_start):
                        if input_ids[j] == im_end_id:
                            end = j
                            break

                # Determine role from tokens immediately following <|im_start|>.
                role = "unknown"
                body_start = min(start + 1, end)
                if tokenizer is not None and start + 1 < end:
                    probe_ids = input_ids[start + 1 : min(start + 4, end)]
                    probe_text = tokenizer.decode(probe_ids, skip_special_tokens=False)
                    low = probe_text.lstrip().lower()
                    for cand in ("system", "user", "assistant"):
                        if low.startswith(cand):
                            role = cand
                            # Advance body_start past the role header & trailing newline token(s).
                            consumed = ""
                            for k in range(start + 1, min(start + 5, end)):
                                consumed += tokenizer.decode([input_ids[k]], skip_special_tokens=False)
                                body_start = k + 1
                                if "\n" in consumed:
                                    break
                            break
                elif start + 1 < end:
                    # Without tokenizer, assume turn with image tokens or first turn is user.
                    if any(input_ids[j] == image_token_id for j in range(start, end)):
                        role = "user"
                        body_start = start + 1

                if role == "system":
                    for j in range(body_start, end):
                        labels[j] = "system"
                elif role == "user":
                    for j in range(body_start, end):
                        tid = input_ids[j]
                        if tid == image_token_id:
                            labels[j] = "image_orig"
                        elif tid in vision_delims:
                            labels[j] = "template"
                        else:
                            labels[j] = "question"
                else:
                    # Assistant prefix (<|im_start|>assistant\n<think>\n) stays "template".
                    pass
        else:
            # Generic fallback when ChatML markers are absent.
            for j, tid in enumerate(input_ids):
                if tid == image_token_id:
                    labels[j] = "image_orig"
                elif tid in vision_delims:
                    labels[j] = "template"
                else:
                    labels[j] = "question"

        regions: dict[str, list[int]] = {name: [] for name in REGION_NAMES}
        for idx, lbl in enumerate(labels):
            regions[lbl].append(idx)

        img_runs = _find_contiguous_runs(regions["image_orig"])
        return cls(total_len=n, regions=regions, image_orig_runs=img_runs)

    def append_generated(self, count: int = 1, *, in_think: bool = True) -> None:
        target = "cot_think" if in_think else "cot_answer"
        start = self.total_len
        self.regions[target].extend(range(start, start + count))
        self.total_len += count

    def append_injected(
        self,
        total_count: int,
        image_rel_indices: list[int] | None = None,
    ) -> None:
        start = self.total_len
        img_set = set(image_rel_indices or [])
        new_img_abs: list[int] = []
        for offset in range(total_count):
            pos = start + offset
            if offset in img_set:
                self.regions["injected_image"].append(pos)
                new_img_abs.append(pos)
            else:
                self.regions["injected_other"].append(pos)
        if new_img_abs:
            self.injected_image_runs.append(new_img_abs)
        self.total_len += total_count

    def verify_partition(self) -> None:
        """Assert that all regions are disjoint and cover ``[0, total_len)`` exactly."""
        seen: list[int] = []
        for name in REGION_NAMES:
            seen.extend(self.regions[name])
        if len(seen) != self.total_len or set(seen) != set(range(self.total_len)):
            raise AssertionError(
                f"SpanTracker partition mismatch: total_len={self.total_len}, "
                f"covered={len(seen)}, unique={len(set(seen))}"
            )

    def aggregate_attention(self, attn_vec: np.ndarray) -> dict[str, Any]:
        """Aggregate a 1D attention vector ``(k_len,)`` into semantic region masses."""
        vec = np.asarray(attn_vec, dtype=np.float64)
        k_len = int(vec.shape[0])
        out: dict[str, Any] = {}
        total = 0.0
        for name in REGION_NAMES:
            idxs = self.regions[name]
            if idxs:
                valid = [i for i in idxs if i < k_len]
                val = float(vec[valid].sum()) if valid else 0.0
            else:
                val = 0.0
            out[name] = val
            total += val
        out["cot"] = out["cot_think"] + out["cot_answer"]
        out["total_image"] = out["image_orig"] + out["injected_image"]
        out["mass_sum"] = total
        if len(self.image_orig_runs) > 1:
            out["image_orig_per_copy"] = [
                float(vec[[i for i in run if i < k_len]].sum()) if run else 0.0
                for run in self.image_orig_runs
            ]
        if self.injected_image_runs:
            out["injected_image_per_run"] = [
                float(vec[[i for i in run if i < k_len]].sum()) if run else 0.0
                for run in self.injected_image_runs
            ]
        return out

    def extract_spatial_map(
        self,
        attn_vec: np.ndarray,
        grid_hw: tuple[int, int] | None,
        copy_idx: int = 0,
    ) -> np.ndarray | None:
        """Reshape 1D image-token attention into 2D ``(H_m, W_m)`` grid for original-image overlay."""
        if grid_hw is None or copy_idx >= len(self.image_orig_runs):
            return None
        run = self.image_orig_runs[copy_idx]
        gh, gw = grid_hw
        if len(run) != gh * gw:
            return None
        vec = np.asarray(attn_vec, dtype=np.float32)
        if run[-1] >= vec.shape[0]:
            return None
        return vec[run].reshape(gh, gw)


def _resolve_attention_modules(model) -> list[Any]:
    """Return decoder attention modules (works with Qwen3-VL and lightweight mock models)."""
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention

        mods = [m for m in model.modules() if isinstance(m, Qwen3VLTextAttention)]
        if mods:
            return mods
    except ImportError:
        pass
    # Fallback for mock/unit-test models exposing ``layer_idx`` + ``config``.
    return [
        m for m in model.modules()
        if hasattr(m, "layer_idx") and hasattr(m, "config") and hasattr(m, "register_forward_hook")
    ]


class DiagnosticAttentionTracer:
    """On-demand multi-depth attention recorder for Qwen3-VL decoding."""

    def __init__(
        self,
        model,
        shallow_layers: tuple[int, ...] = (2, 3, 4, 5),
        mid_layers: tuple[int, ...] = (16, 17, 18, 19),
        deep_layers: tuple[int, ...] = (30, 31, 32, 33),
    ) -> None:
        self.model = model
        self.modules = _resolve_attention_modules(model)
        available_ids = {int(m.layer_idx) for m in self.modules}

        self.band_layers: dict[str, tuple[int, ...]] = {
            "shallow": tuple(l for l in shallow_layers if l in available_ids),
            "mid": tuple(l for l in mid_layers if l in available_ids),
            "deep": tuple(l for l in deep_layers if l in available_ids),
        }
        self.monitored_layers: set[int] = set()
        for ls in self.band_layers.values():
            self.monitored_layers.update(ls)

        self.capture_active: bool = False
        self._step_buf: dict[int, np.ndarray] = {}
        self.records: list[dict[str, Any]] = []
        self.spatial_snapshots: list[dict[str, Any]] = []
        self._orig_impls: dict[int, Any] = {}
        self._hooks: list[Any] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        for mod in self.modules:
            lid = int(mod.layer_idx)
            self._orig_impls[lid] = getattr(mod.config, "_attn_implementation", "sdpa")

            def _pre_hook(module, args, kwargs, _lid=lid):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                single_step = hs is not None and getattr(hs, "ndim", 0) >= 2 and hs.shape[1] == 1
                want_eager = self.capture_active and single_step and (_lid in self.monitored_layers)
                module.config._attn_implementation = "eager" if want_eager else "sdpa"

            def _fwd_hook(module, args, out, _lid=lid):
                if not self.capture_active or _lid not in self.monitored_layers:
                    return
                if out is None or not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                    return
                w = out[1]
                # w shape: (batch, num_heads, q_len, k_len) -> average over ALL heads.
                vec = w[0, :, -1, :].float().mean(dim=0).detach().cpu().numpy()
                self._step_buf[_lid] = vec

            self._hooks.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
            self._hooks.append(mod.register_forward_hook(_fwd_hook))

    def reset_episode(self) -> None:
        self._step_buf.clear()
        self.records = []
        self.spatial_snapshots = []
        self.capture_active = False

    def clear_step_buffer(self) -> None:
        self._step_buf.clear()

    def commit_step(
        self,
        step: int,
        phase: str,
        span_tracker: SpanTracker,
        grid_hw: tuple[int, int] | None = None,
        *,
        capture_spatial: bool = False,
        spatial_max_snapshots: int = 12,
    ) -> dict[str, Any] | None:
        """Aggregate captured layer attention into shallow/mid/deep band records."""
        if not self._step_buf:
            return None

        entry: dict[str, Any] = {
            "step": int(step),
            "kv_len": int(span_tracker.total_len),
            "phase": phase,
        }
        spatial_bands: list[np.ndarray] = []
        spatial_ok = bool(capture_spatial and grid_hw is not None and len(self.spatial_snapshots) < spatial_max_snapshots)

        for band in DEPTH_BANDS:
            vecs = [self._step_buf[l] for l in self.band_layers[band] if l in self._step_buf]
            if not vecs:
                entry[band] = None
                spatial_ok = False
                continue
            min_len = min(v.shape[0] for v in vecs)
            band_vec = np.mean([v[:min_len] for v in vecs], axis=0)
            entry[band] = span_tracker.aggregate_attention(band_vec)
            if spatial_ok:
                smap = span_tracker.extract_spatial_map(band_vec, grid_hw, copy_idx=0)
                if smap is None:
                    spatial_ok = False
                else:
                    spatial_bands.append(smap)

        self.records.append(entry)
        if spatial_ok and len(spatial_bands) == len(DEPTH_BANDS):
            self.spatial_snapshots.append({
                "step": int(step),
                "phase": phase,
                "maps": np.stack(spatial_bands, axis=0).astype(np.float16),  # (3, H_m, W_m)
            })
        self._step_buf.clear()
        return entry

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for mod in self.modules:
            lid = int(mod.layer_idx)
            if lid in self._orig_impls:
                mod.config._attn_implementation = self._orig_impls[lid]


def summarize_attention_trace(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute compact episode-level attention summary (mean + early-vs-late decay)."""
    if not records:
        return {}
    out: dict[str, Any] = {"n_samples": len(records)}
    n = len(records)
    k = max(1, n // 5)
    for band in DEPTH_BANDS:
        valid = [r[band] for r in records if r.get(band)]
        if not valid:
            continue
        keys = ("system", "image_orig", "question", "template", "cot", "cot_think",
                "cot_answer", "injected_image", "injected_other", "total_image")
        band_summary: dict[str, Any] = {
            key: float(np.mean([v[key] for v in valid])) for key in keys
        }
        img_vals = [v["image_orig"] for v in valid]
        tot_img_vals = [v["total_image"] for v in valid]
        band_summary["image_orig_first20pct"] = float(np.mean(img_vals[:k]))
        band_summary["image_orig_last20pct"] = float(np.mean(img_vals[-k:]))
        band_summary["total_image_first20pct"] = float(np.mean(tot_img_vals[:k]))
        band_summary["total_image_last20pct"] = float(np.mean(tot_img_vals[-k:]))
        if "image_orig_per_copy" in valid[0]:
            n_copies = len(valid[0]["image_orig_per_copy"])
            band_summary["image_orig_per_copy"] = [
                float(np.mean([v["image_orig_per_copy"][c] for v in valid]))
                for c in range(n_copies)
            ]
        out[band] = band_summary
    return out
