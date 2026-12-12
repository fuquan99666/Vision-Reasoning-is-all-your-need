"""SAVP-CoT streaming inference engine for Qwen3-VL-8B-Thinking / Instruct.

Integrates all 4 SAVP-CoT modules with the 5 architectural pitfall fixes:
  1. Pre-CoT & Mid-CoT StructuredVisualPool with DeepStack-faithful causal chunk prefill.
  2. MAD Value-norm Visual Sink purification (avoiding Qwen3-VL's k_norm trap + <BOS> guard).
  3. Zero-LLM visual phrase extraction + SigLIP-2 fallback + safe no-box skip on math/diagrams.
  4. Sentence-boundary AnchorCheckpoint with atomic 4-tuple Context Reset.
  5. Homomorphic fp32 3D M-RoPE visual re-anchoring & Answer-Step Pool Contrastive Decoding (APCD).
"""

from __future__ import annotations

import hashlib
import inspect
import math
import random
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..diagnostics.attention import DiagnosticAttentionTracer, SpanTracker, summarize_attention_trace
from ..diagnostics.engine import (
    DiagRunResult,
    _decode_keep_think,
    _extract_image_and_deepstack,
    _get_cache_from_output,
    _sample_next_token,
    build_single_turn_prompt,
    make_1d_mrope_positions,
    make_vision_block_positions,
)
from ..naive.cache_utils import make_contiguous_1d_mrope_positions, make_readonly_cache_view
from ..naive.interventions import apply_vcd_safety_valve, build_4d_additive_mask
from .cache_ops import (
    AnchorCheckpoint,
    ReanchorRunSpec,
    compact_cache_and_spans,
    compute_value_norms_from_kv,
    detect_visual_sinks_mad,
    make_anchor_checkpoint,
    reanchor_visual_runs_3d_mrope,
    snapshot_run_keys_fp32,
    truncate_cache,
    verify_cache_span_invariant,
)
from .calibration import (
    OnlineEntropyTracker,
    apply_calibration_overrides,
    extract_visual_subqueries,
    has_reflection_cue,
    has_visual_cue,
    is_paragraph_boundary,
    is_sentence_boundary,
)
from .replay import FIXED_TOKENS, ReflectionSignal, ReplaySchedule
from .config import (COMPRESSED, EXPERIMENTS, PLANNED_CONDITIONS, REGROUND, REPLAY_CONDITIONS,
                     SEMANTIC, VIEW_CONDITIONS, ConditionProfile, SavpConfig, resolve_condition_profile)
from .static_pool import CropPlan
from .pool import CropSlot, StructuredVisualPool
from .saliency import SaliencyExpert


@dataclass
class SavpRunResult:
    """Wraps standard :class:`DiagRunResult` plus SAVP telemetry and pool metadata."""

    diag: DiagRunResult
    extra_metrics: dict[str, Any] = field(default_factory=dict)
    pool_slots: list[dict[str, Any]] = field(default_factory=list)
    crop_images: list[tuple[int, Any]] = field(default_factory=list)


def _resize_heatmap_2d(heatmap: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Pure-NumPy bilinear/nearest resize of a 2D saliency map to ``(H_m, W_m)``."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    arr = np.asarray(heatmap, dtype=np.float32)
    sh, sw = arr.shape
    if (sh, sw) == (th, tw):
        return arr
    ys = np.clip((np.arange(th) + 0.5) * sh / max(1, th) - 0.5, 0.0, max(0, sh - 1))
    xs = np.clip((np.arange(tw) + 0.5) * sw / max(1, tw) - 0.5, 0.0, max(0, sw - 1))
    yi = np.round(ys).astype(int)
    xi = np.round(xs).astype(int)
    return arr[np.ix_(yi, xi)].astype(np.float32)


class Qwen3VLSavpEngine:
    """Streaming controller implementing SAVP-CoT Stage 0-4 on Qwen3-VL."""

    def __init__(self, model: Any, processor: Any, spec: Any, device: str = "cuda:0") -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.spec = spec
        self.device = device

        self._core = getattr(model, "model", model)
        self._lang = getattr(self._core, "language_model", self._core)
        self._lm_head = getattr(model, "lm_head")
        self._embed_tokens = self._core.get_input_embeddings()

        lm_params = set(inspect.signature(self._lang.forward).parameters)
        self._cache_kwarg = (
            "cache" if ("cache" in lm_params and "past_key_values" not in lm_params)
            else "past_key_values"
        )
        self._accepts_cache_position = "cache_position" in lm_params
        self._accepts_deepstack = "deepstack_visual_embeds" in lm_params

        cfg_obj = getattr(model, "config", None)
        self.vision_start_id = int(getattr(cfg_obj, "vision_start_token_id", 151652))
        self.vision_end_id = int(getattr(cfg_obj, "vision_end_token_id", 151653))
        self.image_token_id = int(getattr(cfg_obj, "image_token_id", spec.image_token_id))
        vis_cfg = getattr(cfg_obj, "vision_config", None)
        self.spatial_merge_size = int(getattr(vis_cfg, "spatial_merge_size", 2))

        eos = self.tokenizer.eos_token_id
        self.eos_ids: set[int] = (
            set(eos) if isinstance(eos, (list, tuple, set))
            else ({int(eos)} if eos is not None else set())
        )

    def _build_inputs(
        self,
        prompt: str,
        images: list[Any] | None,
        *,
        max_pixels: int,
        min_pixels: int,
    ) -> dict[str, Any]:
        import torch

        if images:
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = int(max_pixels)
                if hasattr(ip, "min_pixels"):
                    ip.min_pixels = int(min_pixels)

        kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        inputs = self.processor(**kwargs)
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

    def _encode_crop_features(self, crop_img: Any, cfg: Any) -> tuple[Any, list[Any], Any]:
        """Encode a single crop image through Qwen3-VL ViT + DeepStack mergers."""
        import torch

        if not hasattr(self.model, "get_image_features"):
            # Lightweight fallback for unit-test mock models without a vision encoder.
            hidden = int(self._embed_tokens.weight.shape[-1])
            dtype = self._embed_tokens.weight.dtype
            img_embeds = torch.randn((4, hidden), device=self.device, dtype=dtype) * 0.1
            grid_thw = torch.tensor([1, 4, 4], dtype=torch.long, device=self.device)
            return img_embeds, [], grid_thw

        ip = getattr(self.processor, "image_processor", None)
        prev_max = getattr(ip, "max_pixels", None) if ip is not None else None
        prev_min = getattr(ip, "min_pixels", None) if ip is not None else None
        try:
            if ip is not None:
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = int(cfg.savp.crop_max_pixels)
                if hasattr(ip, "min_pixels"):
                    ip.min_pixels = int(cfg.generation.min_pixels)
            if ip is not None:
                vis_inputs = ip(images=crop_img, return_tensors="pt")
            else:
                vis_inputs = self.processor(text=[""], images=[crop_img], return_tensors="pt")
        finally:
            if ip is not None:
                if prev_max is not None:
                    ip.max_pixels = prev_max
                if prev_min is not None:
                    ip.min_pixels = prev_min

        pv = vis_inputs["pixel_values"].to(self.device)
        grid_thw = vis_inputs["image_grid_thw"].to(self.device)
        with torch.no_grad():
            vis_out = self.model.get_image_features(pv, grid_thw)
        img_embeds, ds_list = _extract_image_and_deepstack(vis_out)
        return img_embeds.detach(), [f.detach() for f in ds_list], grid_thw[0].detach()

    def _forward_lm_chunk(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        kv_len: int,
        attention_mask_override: Any = None,
        visual_pos_masks: Any = None,
        deepstack_visual_embeds: list[Any] | None = None,
        use_cache: bool = True,
    ) -> tuple[Any, Any]:
        import torch

        chunk_len = int(inputs_embeds.shape[1])
        total_len = kv_len + chunk_len
        attn_mask = (
            attention_mask_override
            if attention_mask_override is not None
            else torch.ones((1, total_len), dtype=torch.long, device=self.device)
        )
        kwargs: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            "position_ids": position_ids,
            "attention_mask": attn_mask,
            self._cache_kwarg: past_key_values,
            "use_cache": use_cache,
        }
        if self._accepts_cache_position:
            kwargs["cache_position"] = torch.arange(kv_len, total_len, dtype=torch.long, device=self.device)
        if self._accepts_deepstack and visual_pos_masks is not None and deepstack_visual_embeds:
            kwargs["visual_pos_masks"] = visual_pos_masks
            kwargs["deepstack_visual_embeds"] = deepstack_visual_embeds

        out = self._lang(**kwargs)
        last_hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        logits = self._lm_head(last_hidden[:, -1:, :])
        new_cache = _get_cache_from_output(out)
        return logits[:, -1, :], new_cache

    def _compute_self_attn_map(self, image: Any, query: str, cfg: Any) -> tuple[np.ndarray, tuple[int, int]]:
        """Question-conditioned self-attention saliency fallback for H3 ``pool_self_attn``."""
        import torch

        if not hasattr(self.model, "get_image_features"):
            return np.ones((8, 8), dtype=np.float32), (8, 8)
        prompt = build_single_turn_prompt(
            self.processor, query, n_images=1, system_prompt=cfg.diag.system_prompt
        )
        inputs = self._build_inputs(
            prompt,
            [image],
            max_pixels=cfg.generation.max_pixels,
            min_pixels=cfg.generation.min_pixels,
        )
        grid_thw = inputs.get("image_grid_thw")
        h_m = max(1, int(grid_thw[0, 1].item()) // self.spatial_merge_size)
        w_m = max(1, int(grid_thw[0, 2].item()) // self.spatial_merge_size)
        tracker = SpanTracker.from_prompt_ids(
            inputs["input_ids"][0].tolist(),
            image_token_id=self.image_token_id,
            vision_start_id=self.vision_start_id,
            vision_end_id=self.vision_end_id,
            tokenizer=self.tokenizer,
        )
        saliency_layers = tuple(cfg.diag.saliency_layers)
        tracer = DiagnosticAttentionTracer(
            self.model,
            shallow_layers=saliency_layers,
            mid_layers=saliency_layers,
            deep_layers=saliency_layers,
        )
        try:
            with torch.no_grad():
                tracer.capture_active = False
                if hasattr(self._core, "rope_deltas"):
                    self._core.rope_deltas = None
                pre = self.model(**inputs, use_cache=True)
                pkv = _get_cache_from_output(pre)
                plen = int(inputs["input_ids"].shape[1])
                rd = getattr(self._core, "rope_deltas", None)
                npos = plen + (int(rd.reshape(-1)[0].item()) if rd is not None else 0)
                first_tok = int(torch.argmax(pre.logits[0, -1, :]).item())
                emb = self._embed_tokens(torch.tensor([[first_tok]], dtype=torch.long, device=self.device))
                pid = make_1d_mrope_positions(npos, 1, device=self.device)
                tracer.clear_step_buffer()
                tracer.capture_active = True
                self._forward_lm_chunk(inputs_embeds=emb, position_ids=pid, past_key_values=pkv, kv_len=plen)
                tracer.capture_active = False
                vecs = list(tracer._step_buf.values())
        finally:
            tracer.remove()

        if not vecs:
            return np.ones((h_m, w_m), dtype=np.float32), (h_m, w_m)
        smap = tracker.extract_spatial_map(np.mean(vecs, axis=0), (h_m, w_m), copy_idx=0)
        if smap is None:
            return np.ones((h_m, w_m), dtype=np.float32), (h_m, w_m)
        smin, smax = float(smap.min()), float(smap.max())
        if smax > smin + 1e-8:
            smap = (smap - smin) / (smax - smin)
        return smap.astype(np.float32), (h_m, w_m)

    def _build_visual_mount_chunk(
        self,
        *,
        slots: list[CropSlot],
        cue_text: str,
        start_rope_pos: int,
    ) -> tuple[Any, Any, int, Any, list[Any] | None, list[int], list[tuple[CropSlot, list[int], int, int]]]:
        """Build DeepStack-compatible ``[<|vision_start|>, crop_embeds, <|vision_end|>, ...] + cue``."""
        import torch

        dtype = self._embed_tokens.weight.dtype
        v_start = self._embed_tokens(torch.tensor([[self.vision_start_id]], dtype=torch.long, device=self.device))
        v_end = self._embed_tokens(torch.tensor([[self.vision_end_id]], dtype=torch.long, device=self.device))

        emb_parts: list[Any] = []
        pos_parts: list[Any] = []
        img_rel_all: list[int] = []
        slot_bindings: list[tuple[CropSlot, list[int], int, int]] = []
        ds_per_layer: list[list[Any]] = []
        cur = int(start_rope_pos)
        offset = 0

        for slot in slots:
            n_img = int(slot.image_embeds.shape[0])
            v_img = slot.image_embeds.unsqueeze(0).to(device=self.device, dtype=dtype)
            block_emb = torch.cat([v_start, v_img, v_end], dim=1)
            block_pos, next_cur = make_vision_block_positions(
                cur, slot.grid_thw, self.spatial_merge_size, device=self.device
            )
            rel_indices = list(range(offset + 1, offset + 1 + n_img))
            img_rel_all.extend(rel_indices)
            span_3d = max(1, int(next_cur - cur))
            slot_bindings.append((slot, rel_indices, cur + 1, span_3d))

            emb_parts.append(block_emb)
            pos_parts.append(block_pos)
            if slot.deepstack_embeds:
                for l_idx, feat in enumerate(slot.deepstack_embeds):
                    while len(ds_per_layer) <= l_idx:
                        ds_per_layer.append([])
                    ds_per_layer[l_idx].append(feat.to(device=self.device, dtype=dtype))

            offset += int(block_emb.shape[1])
            cur = int(next_cur)

        if cue_text:
            cue_ids = self.tokenizer(cue_text, add_special_tokens=False).input_ids
            if cue_ids:
                cue_emb = self._embed_tokens(torch.tensor([cue_ids], dtype=torch.long, device=self.device))
                cue_pos = make_1d_mrope_positions(cur, len(cue_ids), device=self.device)
                emb_parts.append(cue_emb)
                pos_parts.append(cue_pos)
                cur += len(cue_ids)

        embeds = torch.cat(emb_parts, dim=1)
        pos = torch.cat(pos_parts, dim=2)
        chunk_len = int(embeds.shape[1])
        vis_mask = torch.zeros((1, chunk_len), dtype=torch.bool, device=self.device)
        if img_rel_all:
            vis_mask[0, img_rel_all] = True
        ds_cat = [torch.cat(lst, dim=0) for lst in ds_per_layer] if ds_per_layer else None
        return embeds, pos, cur, vis_mask, ds_cat, img_rel_all, slot_bindings

    def _view_forward(self, inputs, generated_ids, images, kinds, start, verify):
        """Rebuild with separate native vision blocks and explicit M-RoPE positions."""
        import torch

        ip = self.processor.image_processor
        original_grid = inputs["image_grid_thw"]
        if images:
            batch = ip(images=images, return_tensors="pt")
            grid = batch["image_grid_thw"].to(self.device)
            pixels = batch["pixel_values"].to(self.device)
        else:
            grid, pixels = original_grid[:0], inputs["pixel_values"][:0]
        if len(grid) != len(kinds) or len(original_grid) not in (1, 2):
            raise ValueError("Unexpected view count")
        first = int(original_grid[0].prod())
        offset = 0
        for kind, g in zip(kinds, grid):
            index = 0 if kind == "G" else 1
            if kind not in ("small", "new") and not torch.equal(g, original_grid[index]):
                raise ValueError("Replay grid changed")
            patches = int(g.prod())
            if kind in ("A", "G"):
                src = first if index else 0
                if not torch.equal(pixels[offset:offset+patches], inputs["pixel_values"][src:src+patches]):
                    raise ValueError("Replayed patches differ from prefill")
            offset += patches
        blocks, suffix, spans = [], [], []
        end = start
        for g in grid:
            pos, end = make_vision_block_positions(end, g, self.spatial_merge_size, device=self.device)
            blocks.append(pos)
            n = int(g.prod()) // self.spatial_merge_size**2
            spans.append([len(suffix)+1, len(suffix)+1+n])
            suffix.extend([self.vision_start_id, *([self.image_token_id]*n), self.vision_end_id])
        ids = inputs["input_ids"]
        prefix, delta = self._core.get_rope_index(ids, image_grid_thw=inputs["image_grid_thw"])
        if ids.shape[1] + int(delta.item()) + len(generated_ids) != start:
            raise ValueError("Invalid view position")
        text = torch.arange(start-len(generated_ids), start, device=ids.device).expand(3, 1, -1)
        pos = torch.cat([prefix, text, *blocks], dim=-1)
        ids = torch.cat([ids, ids.new_tensor([generated_ids + suffix])], dim=1)
        all_grid = torch.cat([inputs["image_grid_thw"], grid])
        all_pixels = torch.cat([inputs["pixel_values"], pixels])
        args = dict(input_ids=ids, attention_mask=torch.ones_like(ids), image_grid_thw=all_grid,
                    pixel_values=all_pixels, logits_to_keep=1)
        layers = []
        def check_features(module, args, output):
            features, deep = _extract_image_and_deepstack(output)
            count = int(all_grid.prod(dim=1).sum()) // self.spatial_merge_size**2
            if not deep or any(x.shape[0] != count for x in [features, *deep]):
                raise ValueError("Invalid replay DeepStack")
            layers.append(len(deep))
        with self._core.visual.register_forward_hook(check_features):
            out = self.model(**args, position_ids=pos, use_cache=True)
        actual = out.logits[:, -1, :]
        meta = dict(grid=grid.tolist(), deepstack_layers=layers[0],
                    rgb=[hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() for im in images])
        if verify:
            native, delta = self._core.get_rope_index(ids, image_grid_thw=all_grid)
            if not torch.equal(native, pos) or ids.shape[1] + int(delta.item()) != end:
                raise ValueError("Native replay position mismatch")
            # Independent batch processing vs one image at a time.
            singles = [ip(images=[im], return_tensors="pt") for im in images]
            reference_pixels = torch.cat([x["pixel_values"] for x in singles]).to(self.device) if images else pixels
            if not torch.equal(reference_pixels, pixels):
                raise ValueError("Image batch preprocessing changed")
            previous = self._core.rope_deltas
            try:
                self._core.rope_deltas = None
                reference = self.model(**args, use_cache=False).logits[:, -1, :]
            finally:
                self._core.rope_deltas = previous
            meta["verification"] = self._compare_logits(actual, reference)
        return actual, _get_cache_from_output(out), end, spans, meta

    def _recompute_replay(self, inputs, generated_ids, positions, end):
        """Rebuild the whole cache with explicit replay positions and original pixels."""
        import torch

        grid = inputs["image_grid_thw"]
        patches = int(grid[-1].prod().item())
        pixels = inputs["pixel_values"]
        ids = inputs["input_ids"]
        prefix, delta = self._core.get_rope_index(ids, image_grid_thw=grid)
        start = ids.shape[1] + int(delta.item())
        text = torch.arange(start, start + len(generated_ids), device=ids.device).expand(3, 1, -1)
        pos = torch.cat([prefix, text, positions], dim=-1)
        if int(pos.max()) + 1 != end:
            raise ValueError("Replay RoPE continuation mismatch")
        image = [self.image_token_id] * (positions.shape[-1] - 2)
        suffix = generated_ids + [self.vision_start_id, *image, self.vision_end_id]
        ids = torch.cat([ids, ids.new_tensor([suffix])], dim=1)
        out = self.model(input_ids=ids, position_ids=pos, attention_mask=torch.ones_like(ids),
                         image_grid_thw=torch.cat([grid, grid[-1:]]),
                         pixel_values=torch.cat([pixels, pixels[-patches:]]),
                         use_cache=True, logits_to_keep=1)
        return out.logits[:, -1, :], _get_cache_from_output(out)

    def _verify_replay(self, inputs, generated_ids, actual):
        """Smoke only: independently recompute the entire multimodal prefix without KV."""
        import torch

        grid = inputs["image_grid_thw"]
        patches = int(grid[-1].prod().item())
        pixels = inputs["pixel_values"]
        count = patches // self.spatial_merge_size**2
        suffix = generated_ids + [self.vision_start_id] + [self.image_token_id]*count + [self.vision_end_id]
        ids = inputs["input_ids"]
        ids = torch.cat([ids, ids.new_tensor([suffix])], dim=1)
        previous = self._core.rope_deltas
        try:
            self._core.rope_deltas = None
            reference = self.model(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                image_grid_thw=torch.cat([grid, grid[-1:]]),
                pixel_values=torch.cat([pixels, pixels[-patches:]]),
                use_cache=False, logits_to_keep=1,
            ).logits[:, -1, :]
        finally:
            self._core.rope_deltas = previous
        return self._compare_logits(actual, reference)

    @staticmethod
    def _compare_logits(actual, reference):
        p, q = actual.float().softmax(-1), reference.float().softmax(-1)
        return dict(max_logit_error=float((actual.float()-reference.float()).abs().max()),
                    max_probability_error=float((p-q).abs().max()),
                    total_variation=float((p-q).abs().sum()/2),
                    same_argmax=bool(p.argmax() == q.argmax()))

    def generate(
        self,
        *,
        question: str,
        images: list[Any] | None,
        cfg: Any,
        condition: str = "stage4_full",
        saliency_expert: SaliencyExpert | None = None,
        max_new_tokens: int | None = None,
        target_random_triggers: int | None = None,
        crop_plan: CropPlan | None = None,
        initial_candidates=(),
    ) -> SavpRunResult:
        """Run one full SAVP-CoT generation episode under ``condition``."""
        import torch

        diag = cfg.diag
        gen_cfg = cfg.generation
        savp_cfg: SavpConfig = apply_calibration_overrides(cfg.savp)
        profile: ConditionProfile = resolve_condition_profile(condition, savp_cfg)
        cap = int(max_new_tokens if max_new_tokens is not None else gen_cfg.max_new_tokens)

        images_list = list(images) if images else []
        if not images_list:
            raise ValueError("Qwen3VLSavpEngine.generate requires at least 1 input image")
        orig_image = images_list[0]
        expert = saliency_expert or SaliencyExpert(savp_cfg, device=self.device)

        pool = StructuredVisualPool(orig_image, max_slots=savp_cfg.max_slots)
        crop_cache_hit = False
        saliency_calls = 0
        saliency_latency_ms = 0.0

        # ------------------------------------------------------------------ Phase 1: Pre-CoT Visual Pool
        if (condition in PLANNED_CONDITIONS) != (crop_plan is not None):
            raise ValueError("CropPlan must be supplied exactly for planned conditions")
        replay = None
        first_spike = None
        reflection = ReflectionSignal() if condition == "replay_reflection" else None
        multi = condition in VIEW_CONDITIONS
        adaptive = condition == "replay_adaptive"
        small = None
        decision = {}
        replacement = None
        semantic = None
        if condition in REGROUND or condition in SEMANTIC:
            from .evidence import QuestionEvidenceParser
            from .evidence_query import IDENTITY, clauses, model_request, request_for
            from .reground import RECOVER, reground
            from .retrieval import EvidenceRetriever
            from .static_pool import EvidenceCropPlanner
            spec = QuestionEvidenceParser().parse(question)
            searcher = EvidenceRetriever(savp_cfg, device=self.device)
            planner = EvidenceCropPlanner(cfg, self.processor.image_processor)
        if condition in COMPRESSED and crop_plan.box:
            from .views import compressed_global
            ip = self.processor.image_processor
            small = compressed_global(orig_image, COMPRESSED[condition], ip.patch_size * ip.merge_size)
        use_global = condition in ("replay_global", "replay_joint", "replay_joint_pool") or small is not None
        use_pool = condition in ("replay_local_pool", "replay_joint_pool")
        entropy_mode = multi or condition == "replay_entropy"
        if multi and not savp_cfg.replay_recompute:
            raise ValueError("Global and pooled replay require replay_recompute=true")
        if condition in REPLAY_CONDITIONS:
            replay = ReplaySchedule(
                crop_plan.crop_tokens,
                entropy_threshold=savp_cfg.z_trig if entropy_mode else None,
                global_tokens=(small.width * small.height // (ip.patch_size * ip.merge_size)**2
                               if small is not None else crop_plan.global_tokens if use_global else 0),
                global_only=condition == "replay_global",
                reflection=reflection is not None,
            )
        need_init_saliency = profile.use_static_pool or (profile.sink_mode != "none")
        if crop_plan is not None:
            slot = crop_plan.slot(orig_image, savp_cfg.retrieval_dir)
            crop_cache_hit = bool(slot and slot.crop_img.info.get("savp_cache_hit"))
            if slot is not None:
                pool.slots.append(slot)
        elif need_init_saliency and profile.saliency_backend != "none":
            pre_phrases = extract_visual_subqueries("", question, is_pre_cot=True, max_phrases=3)
            need_hmap = profile.sink_mode != "none"
            sal_out = expert.detect(
                orig_image,
                pre_phrases,
                backend=profile.saliency_backend,
                threshold_free_top1=profile.threshold_free_top1,
                self_attn_fn=(lambda img, q: self._compute_self_attn_map(img, q, cfg)),
                question_fallback=question,
                seed=int(diag.seed),
                need_heatmap=need_hmap,
            )
            saliency_calls += 1
            saliency_latency_ms += sal_out.latency_ms
            pool.global_slots[0].saliency_map = sal_out.heatmap
            if profile.use_static_pool:
                for cand in sal_out.candidates:
                    pool.try_admit(
                        cand,
                        step=0,
                        cfg=savp_cfg,
                        threshold_free_override=profile.threshold_free_top1,
                    )
        # Bind only the final admitted slots, after all upgrades and replacements.
        static_crops = [slot.crop_img for slot in pool.slots]
        views = None
        if (use_pool or condition in SEMANTIC or adaptive) and static_crops:
            from .views import build_views
            views = build_views(orig_image, crop_plan, static_crops[0], savp_cfg)
            if condition in SEMANTIC or adaptive:
                from .semantic_pool import SemanticPool
                feature_start = time.perf_counter()
                semantic = SemanticPool(searcher, views)
                feature_ms = (time.perf_counter()-feature_start)*1000

        prompt = build_single_turn_prompt(
            self.processor,
            question,
            n_images=1 + len(static_crops),
            system_prompt=diag.system_prompt,
        )
        prefill_images = [orig_image] + static_crops
        inputs = self._build_inputs(
            prompt,
            prefill_images,
            max_pixels=gen_cfg.max_pixels,
            min_pixels=gen_cfg.min_pixels,
        )
        prefill_len = int(inputs["input_ids"].shape[1])

        grid_thw = inputs.get("image_grid_thw")
        grid_hw: tuple[int, int] | None = None
        if grid_thw is not None and grid_thw.shape[0] >= 1:
            grid_hw = (
                max(1, int(grid_thw[0, 1].item()) // self.spatial_merge_size),
                max(1, int(grid_thw[0, 2].item()) // self.spatial_merge_size),
            )

        span_tracker = SpanTracker.from_prompt_ids(
            inputs["input_ids"][0].tolist(),
            image_token_id=self.image_token_id,
            vision_start_id=self.vision_start_id,
            vision_end_id=self.vision_end_id,
            tokenizer=self.tokenizer,
        )

        visual_counts = [len(run) for run in span_tracker.image_orig_runs]
        if crop_plan is not None:
            expected = [crop_plan.global_tokens]
            if crop_plan.box:
                expected.append(crop_plan.crop_tokens)
            if visual_counts != expected:
                raise ValueError(f"Processor changed the visual budget: {visual_counts} vs {expected}")

        # Bind static crop slots to their native prefill KV runs.
        for c_idx, slot in enumerate(pool.slots):
            run_idx = c_idx + 1
            if run_idx < len(span_tracker.image_orig_runs):
                kv_run = list(span_tracker.image_orig_runs[run_idx])
                slot.mounted = True
                slot.kv_indices = kv_run
                slot.orig_anchor_pos = float(kv_run[0]) if kv_run else 0.0
                if grid_thw is not None and run_idx < grid_thw.shape[0]:
                    gh = max(1, int(grid_thw[run_idx, 1].item()) // self.spatial_merge_size)
                    gw = max(1, int(grid_thw[run_idx, 2].item()) // self.spatial_merge_size)
                    slot.span_3d = max(gh, gw)
                else:
                    slot.span_3d = max(1, len(kv_run))

        if span_tracker.image_orig_runs:
            g_run = list(span_tracker.image_orig_runs[0])
            pool.global_slots[0].kv_indices = g_run
            pool.global_slots[0].orig_anchor_pos = float(g_run[0]) if g_run else 0.0
            pool.global_slots[0].grid_hw = grid_hw
            pool.global_slots[0].span_3d = max(grid_hw) if grid_hw else max(1, len(g_run))

        tracer: DiagnosticAttentionTracer | None = None
        if diag.trace_attention:
            tracer = DiagnosticAttentionTracer(
                self.model,
                shallow_layers=diag.shallow_layers,
                mid_layers=diag.mid_layers,
                deep_layers=diag.deep_layers,
            )

        sample_gen = torch.Generator(device=self.device)
        sample_gen.manual_seed(int(diag.seed))
        rng = random.Random(int(diag.seed))

        think_end_str = cfg.model.think_end or "</think>"
        think_end_token_id: int | None = None
        cid = (
            self.tokenizer.convert_tokens_to_ids(think_end_str)
            if hasattr(self.tokenizer, "convert_tokens_to_ids")
            else None
        )
        if isinstance(cid, int) and cid >= 0:
            think_end_token_id = cid
        else:
            enc = self.tokenizer(think_end_str, add_special_tokens=False).input_ids
            if len(enc) == 1:
                think_end_token_id = int(enc[0])

        think_end_inject_ids = self.tokenizer(think_end_str + "\n", add_special_tokens=False).input_ids
        if not think_end_inject_ids and think_end_token_id is not None:
            think_end_inject_ids = [think_end_token_id]

        generated_ids: list[int] = []
        annotated_parts: list[str] = []
        pending_ids: list[int] = []
        events: list[dict[str, Any]] = []
        forced_capture_steps: set[int] = {0}

        in_think = True
        think_end_step: int | None = None
        hit_max_tokens = False
        spatial_interval = max(1, cap // max(1, diag.spatial_max_snapshots))

        entropy_tracker = OnlineEntropyTracker(savp_cfg)
        ref_count = 0
        steps_since_trigger = savp_cfg.min_trigger_gap
        early_stopped = False
        early_stop_reason = ""
        trigger_reasons: list[str] = []
        context_resets = 0
        context_tokens_pruned = 0
        sink_detected_count = 0
        sink_dropped_frac = 0.0
        mrope_reanchors = 0
        apcd_applied_steps = 0
        apcd_skipped_singleton_steps = 0
        apcd_flip_argmax_steps = 0
        answer_step_count = 0
        max_entropy_z = 0.0
        min_recent_mu_ratio = 1.0
        random_triggers_left = target_random_triggers
        approx_sentences_left = 10

        def _is_think_end_candidate(cand_tok: int) -> bool:
            if think_end_token_id is not None and cand_tok == think_end_token_id:
                return True
            probe = self.tokenizer.decode(generated_ids[-15:] + [cand_tok], skip_special_tokens=False)
            return think_end_str in probe

        def _logits_entropy(logits_1: Any) -> float:
            probs = torch.softmax(logits_1.float(), dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            return float(ent.item())

        try:
            with torch.no_grad():
                if tracer is not None:
                    tracer.capture_active = False
                if hasattr(self._core, "rope_deltas"):
                    self._core.rope_deltas = None

                # ---------------------------------------------------------- Phase 2: Initial Prefill
                # Host timings include the synchronizing rope delta read below.
                prefill_start = time.perf_counter()
                vision_events = []
                visual = getattr(self._core, "visual", None)
                with ExitStack() as hooks:
                    if replay and replay.crop_tokens and not multi:
                        # A is the last image in prefill. Retain its features, never its LM KV.
                        if visual is None or not self._accepts_deepstack or len(pool.slots) != 1:
                            raise ValueError("Replay requires one crop and Qwen3-VL DeepStack")
                        def retain_crop(module, args, output):
                            features, layers = _extract_image_and_deepstack(output)
                            if not layers or any(x.shape[0] != sum(visual_counts) for x in [features, *layers]):
                                raise ValueError("Unexpected prefill vision layout")
                            crop = pool.slots[0]
                            crop.image_embeds = features[-replay.crop_tokens:].detach().clone()
                            crop.deepstack_embeds = [x[-replay.crop_tokens:].detach().clone() for x in layers]
                            crop.grid_thw = grid_thw[-1]
                        hooks.callback(visual.register_forward_hook(retain_crop).remove)

                    if (PLANNED_CONDITIONS.intersection(savp_cfg.conditions) and visual is not None
                            and str(self.device).startswith("cuda")):
                        def mark_vision(*args):
                            event = torch.cuda.Event(enable_timing=True)
                            event.record(torch.cuda.current_stream(self.device))
                            vision_events.append(event)

                        hooks.callback(visual.register_forward_pre_hook(mark_vision).remove)
                        hooks.callback(visual.register_forward_hook(mark_vision).remove)
                    prefill_out = self.model(**inputs, use_cache=True)
                past_kv = _get_cache_from_output(prefill_out)
                rope_deltas = getattr(self._core, "rope_deltas", None) if grid_thw is not None else None
                prefill_rope_pos = prefill_len + (
                    int(rope_deltas.reshape(-1)[0].item()) if rope_deltas is not None else 0
                )
                cur_rope = float(prefill_rope_pos)
                prefill_ms = (time.perf_counter() - prefill_start) * 1000
                vision_ms = None
                if vision_events:
                    vision_events[-1].synchronize()
                    vision_ms = sum(start.elapsed_time(end)
                                    for start, end in zip(vision_events[::2], vision_events[1::2]))
                kv_len = prefill_len
                verify_cache_span_invariant(past_kv, span_tracker)

                # Stage 4: MAD Value-norm Visual Sink purification on global image
                if profile.sink_mode != "none" and pool.global_slots[0].kv_indices:
                    g_slot = pool.global_slots[0]
                    v_norms = compute_value_norms_from_kv(
                        past_kv, g_slot.kv_indices, savp_cfg.sink_value_layers
                    )
                    sal_flat = None
                    if g_slot.saliency_map is not None and g_slot.grid_hw is not None:
                        hm = _resize_heatmap_2d(g_slot.saliency_map, g_slot.grid_hw)
                        if hm.size == len(g_slot.kv_indices):
                            sal_flat = hm.reshape(-1)
                    sink_mask = detect_visual_sinks_mad(
                        value_norms=v_norms,
                        saliency_flat=sal_flat,
                        mad_k=savp_cfg.sink_mad_k,
                        max_drop_frac=savp_cfg.max_sink_drop_frac,
                    )
                    drop_abs = [g_slot.kv_indices[i] for i, flag in enumerate(sink_mask) if flag]
                    sink_detected_count = len(drop_abs)
                    sink_dropped_frac = (
                        round(len(drop_abs) / float(len(g_slot.kv_indices)), 4)
                        if g_slot.kv_indices else 0.0
                    )
                    if drop_abs:
                        if profile.sink_mode == "prune_kv":
                            old_to_new = compact_cache_and_spans(past_kv, span_tracker, drop_abs)
                            g_slot.kv_indices = [old_to_new[i] for i in g_slot.kv_indices if i in old_to_new]
                            for s in pool.slots:
                                if s.mounted:
                                    s.kv_indices = [old_to_new[i] for i in s.kv_indices if i in old_to_new]
                            kv_len = span_tracker.total_len
                        else:
                            g_slot.sink_masked_indices = drop_abs

                # Stage 4: Capture fp32 Key snapshots for homomorphic 3D M-RoPE re-anchoring
                if profile.reanchor_mode == "inplace_mrope":
                    if pool.global_slots[0].kv_indices:
                        pool.global_slots[0].fp32_keys_by_layer = snapshot_run_keys_fp32(
                            past_kv, pool.global_slots[0].kv_indices
                        )
                    for s in pool.slots:
                        if s.mounted and s.kv_indices:
                            s.fp32_keys_by_layer = snapshot_run_keys_fp32(past_kv, s.kv_indices)

                anchor: AnchorCheckpoint = make_anchor_checkpoint(
                    step=0,
                    kv_len=kv_len,
                    cur_rope=cur_rope,
                    generated_ids_len=0,
                    pending_ids=[],
                    annotated_parts_len=0,
                    span_tracker=span_tracker,
                )

                cur_logits = prefill_out.logits[:, -1, :]
                next_token = _sample_next_token(
                    cur_logits,
                    temperature=gen_cfg.temperature,
                    top_p=gen_cfg.top_p,
                    top_k=gen_cfg.top_k,
                    generator=sample_gen,
                )

                # ---------------------------------------------------------- Phase 3: Streaming Loop
                for step in range(cap):
                    if next_token in self.eos_ids:
                        break

                    step_ent = _logits_entropy(cur_logits)
                    obs = entropy_tracker.observe(step_ent, step) if in_think else None
                    if obs is not None and obs.warmed_up:
                        max_entropy_z = max(max_entropy_z, obs.z_score)
                        if entropy_tracker.mu0 > 1e-6:
                            min_recent_mu_ratio = min(
                                min_recent_mu_ratio,
                                entropy_tracker.recent_mean_entropy() / entropy_tracker.mu0,
                            )

                    recent_tail = (
                        self.tokenizer.decode(generated_ids[-48:], skip_special_tokens=False)
                        if generated_ids else ""
                    )
                    at_para = is_paragraph_boundary(recent_tail)
                    at_sent = is_sentence_boundary(recent_tail)
                    hit_refl = has_reflection_cue(recent_tail[-64:])
                    hit_vis = has_visual_cue(recent_tail[-80:])

                    # Update clean rollback anchor ONLY at sentence boundaries with calm entropy.
                    if (
                        in_think
                        and at_sent
                        and obs is not None
                        and obs.warmed_up
                        and obs.z_score <= 0.5
                    ):
                        anchor = make_anchor_checkpoint(
                            step=step,
                            kv_len=kv_len,
                            cur_rope=cur_rope,
                            generated_ids_len=len(generated_ids),
                            pending_ids=pending_ids,
                            annotated_parts_len=len(annotated_parts),
                            span_tracker=span_tracker,
                        )
                        if approx_sentences_left > 1:
                            approx_sentences_left -= 1

                    # A. Early </think> stop (Stage 1+)
                    if (
                        in_think
                        and profile.use_early_stop
                        and not _is_think_end_candidate(next_token)
                        and think_end_inject_ids
                    ):
                        stop_now, stop_why = entropy_tracker.should_early_stop(
                            think_step=step,
                            at_paragraph_end=at_para,
                            hit_reflection_cue=hit_refl,
                            recent_has_new_visual_cue=hit_vis,
                            ref_count=ref_count,
                        )
                        if stop_now:
                            early_stopped = True
                            early_stop_reason = stop_why
                            if pending_ids:
                                annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
                                pending_ids.clear()
                            annotated_parts.append(f"\n[SAVP EARLY_STOP @step {step} ({stop_why})]\n")
                            inj_emb = self._embed_tokens(
                                torch.tensor([think_end_inject_ids], dtype=torch.long, device=self.device)
                            )
                            inj_pos = make_1d_mrope_positions(int(round(cur_rope)), len(think_end_inject_ids), device=self.device)
                            if tracer is not None:
                                tracer.capture_active = False
                            cur_logits, past_kv = self._forward_lm_chunk(
                                inputs_embeds=inj_emb,
                                position_ids=inj_pos,
                                past_key_values=past_kv,
                                kv_len=kv_len,
                            )
                            kv_len += len(think_end_inject_ids)
                            cur_rope += float(len(think_end_inject_ids))
                            generated_ids.extend(think_end_inject_ids)
                            annotated_parts.append(_decode_keep_think(self.tokenizer, think_end_inject_ids))
                            span_tracker.append_generated(len(think_end_inject_ids), in_think=True)
                            verify_cache_span_invariant(past_kv, span_tracker)
                            in_think = False
                            think_end_step = step
                            events.append({
                                "injection_idx": len(events),
                                "step": step,
                                "kv_start": kv_len - len(think_end_inject_ids),
                                "kv_end": kv_len,
                                "chunk_len": len(think_end_inject_ids),
                                "image_tokens": 0,
                                "mode": "savp_early_stop",
                                "trigger": stop_why,
                            })
                            next_token = _sample_next_token(
                                cur_logits,
                                temperature=gen_cfg.temperature,
                                top_p=gen_cfg.top_p,
                                top_k=gen_cfg.top_k,
                                generator=sample_gen,
                            )
                            if next_token in self.eos_ids:
                                break

                    # B. Mid-CoT Trigger Gate: dynamic saliency mount + atomic Context Reset / 3D re-anchor
                    if in_think and (profile.use_dynamic_pool or profile.reanchor_mode != "none"):
                        trig_interval = profile.periodic_interval_override or savp_cfg.periodic_interval
                        trig_now, trig_why = entropy_tracker.should_trigger_mid_cot(
                            think_step=step,
                            z_score=(obs.z_score if obs is not None else 0.0),
                            at_sentence_end=at_sent,
                            hit_reflection_cue=hit_refl,
                            hit_visual_cue=hit_vis,
                            steps_since_trigger=steps_since_trigger,
                            ref_count=ref_count,
                            trigger_mode=profile.trigger_mode,
                            periodic_interval=trig_interval,
                            rng=rng,
                            target_random_remaining=random_triggers_left,
                            approx_sentences_left=approx_sentences_left,
                        )
                        if trig_now:
                            ref_count += 1
                            steps_since_trigger = 0
                            trigger_reasons.append(trig_why)
                            if random_triggers_left is not None and random_triggers_left > 0:
                                random_triggers_left -= 1

                            newly_admitted: list[CropSlot] = []
                            if profile.use_dynamic_pool and profile.saliency_backend != "none":
                                subqueries = extract_visual_subqueries(
                                    recent_tail, question, is_pre_cot=False, max_phrases=3
                                )
                                if subqueries:
                                    sal_out = expert.detect(
                                        orig_image,
                                        subqueries,
                                        backend=profile.saliency_backend,
                                        threshold_free_top1=profile.threshold_free_top1,
                                        self_attn_fn=(lambda img, q: self._compute_self_attn_map(img, q, cfg)),
                                        question_fallback=question,
                                        seed=int(diag.seed) + step,
                                    )
                                    saliency_calls += 1
                                    saliency_latency_ms += sal_out.latency_ms
                                    for cand in sal_out.candidates:
                                        ok, _r, slot = pool.try_admit(
                                            cand,
                                            step=step,
                                            cfg=savp_cfg,
                                            threshold_free_override=profile.threshold_free_top1,
                                        )
                                        if ok and slot is not None and not slot.mounted:
                                            newly_admitted.append(slot)

                            if newly_admitted:
                                # Encode newly admitted crops through ViT + DeepStack.
                                for slot in newly_admitted:
                                    emb, ds, gthw = self._encode_crop_features(slot.crop_img, cfg)
                                    slot.image_embeds = emb
                                    slot.deepstack_embeds = ds
                                    slot.grid_thw = gthw

                                # Atomic Context Reset to last clean sentence-boundary AnchorCheckpoint.
                                pruned_now = 0
                                if profile.use_context_reset and kv_len > anchor.kv_len:
                                    pruned_now = kv_len - anchor.kv_len
                                    truncate_cache(past_kv, anchor.kv_len)
                                    span_tracker = anchor.span_tracker
                                    kv_len = anchor.kv_len
                                    cur_rope = anchor.cur_rope
                                    generated_ids = generated_ids[: anchor.generated_ids_len]
                                    pending_ids = list(anchor.pending_ids)
                                    annotated_parts = annotated_parts[: anchor.annotated_parts_len]
                                    verify_cache_span_invariant(past_kv, span_tracker)
                                    context_resets += 1
                                    context_tokens_pruned += pruned_now

                                if pending_ids:
                                    annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
                                    pending_ids.clear()

                                (
                                    mount_emb,
                                    mount_pos,
                                    new_rope,
                                    vis_mask,
                                    ds_cat,
                                    img_rel,
                                    bindings,
                                ) = self._build_visual_mount_chunk(
                                    slots=newly_admitted,
                                    cue_text=savp_cfg.mount_cue_text,
                                    start_rope_pos=int(round(cur_rope)),
                                )
                                chunk_len = int(mount_emb.shape[1])
                                kv_before_mount = kv_len
                                if tracer is not None:
                                    tracer.capture_active = False
                                cur_logits, past_kv = self._forward_lm_chunk(
                                    inputs_embeds=mount_emb,
                                    position_ids=mount_pos,
                                    past_key_values=past_kv,
                                    kv_len=kv_before_mount,
                                    visual_pos_masks=vis_mask,
                                    deepstack_visual_embeds=ds_cat,
                                )
                                kv_len = kv_before_mount + chunk_len
                                cur_rope = float(new_rope)
                                span_tracker.append_injected(chunk_len, image_rel_indices=img_rel)
                                verify_cache_span_invariant(past_kv, span_tracker)

                                for slot, rel_idxs, anchor_pos_val, span_3d in bindings:
                                    slot.mounted = True
                                    slot.kv_indices = [kv_before_mount + r for r in rel_idxs]
                                    slot.orig_anchor_pos = float(anchor_pos_val)
                                    slot.span_3d = span_3d
                                    if profile.reanchor_mode == "inplace_mrope":
                                        slot.fp32_keys_by_layer = snapshot_run_keys_fp32(
                                            past_kv, slot.kv_indices
                                        )

                                anchor = make_anchor_checkpoint(
                                    step=step,
                                    kv_len=kv_len,
                                    cur_rope=cur_rope,
                                    generated_ids_len=len(generated_ids),
                                    pending_ids=pending_ids,
                                    annotated_parts_len=len(annotated_parts),
                                    span_tracker=span_tracker,
                                )
                                ev = {
                                    "injection_idx": len(events),
                                    "step": step,
                                    "kv_start": kv_before_mount,
                                    "kv_end": kv_len,
                                    "chunk_len": chunk_len,
                                    "image_tokens": len(img_rel),
                                    "mode": "savp_dynamic_mount",
                                    "trigger": trig_why,
                                    "pruned_tokens": pruned_now,
                                }
                                events.append(ev)
                                annotated_parts.append(
                                    f"\n[SAVP MOUNT #{len(events)} @step {step} ({trig_why}) "
                                    f"+{len(newly_admitted)} crops pruned={pruned_now}]\n"
                                )
                                for off in range(0, diag.attn_window_around_inject + 1):
                                    forced_capture_steps.add(step + off)
                                next_token = _sample_next_token(
                                    cur_logits,
                                    temperature=gen_cfg.temperature,
                                    top_p=gen_cfg.top_p,
                                    top_k=gen_cfg.top_k,
                                    generator=sample_gen,
                                )
                                if next_token in self.eos_ids:
                                    break

                            else:
                                # No new crop admitted -> pure visual forgetting; keep CoT intact.
                                if profile.reanchor_mode == "inplace_mrope":
                                    rotary = getattr(self._lang, "rotary_emb", None)
                                    runs: list[ReanchorRunSpec] = []
                                    g0 = pool.global_slots[0]
                                    if g0.kv_indices and g0.fp32_keys_by_layer:
                                        runs.append(
                                            ReanchorRunSpec(
                                                kv_indices=g0.kv_indices,
                                                fp32_keys_by_layer=g0.fp32_keys_by_layer,
                                                orig_anchor_pos=g0.orig_anchor_pos,
                                                span_3d=g0.span_3d,
                                            )
                                        )
                                    for s in pool.slots:
                                        if s.mounted and s.kv_indices and s.fp32_keys_by_layer:
                                            runs.append(
                                                ReanchorRunSpec(
                                                    kv_indices=s.kv_indices,
                                                    fp32_keys_by_layer=s.fp32_keys_by_layer,
                                                    orig_anchor_pos=s.orig_anchor_pos,
                                                    span_3d=s.span_3d,
                                                )
                                            )
                                    info = reanchor_visual_runs_3d_mrope(
                                        rotary_emb=rotary,
                                        cache=past_kv,
                                        runs=runs,
                                        cur_rope=cur_rope,
                                        reanchor_offset=savp_cfg.reanchor_offset,
                                        device=self.device,
                                    )
                                    if info["reanchored_runs"] > 0:
                                        mrope_reanchors += 1
                                        events.append({
                                            "injection_idx": len(events),
                                            "step": step,
                                            "kv_start": kv_len,
                                            "kv_end": kv_len,
                                            "chunk_len": 0,
                                            "image_tokens": info["tokens_shifted"],
                                            "mode": "savp_mrope_reanchor",
                                            "trigger": trig_why,
                                        })
                                        annotated_parts.append(
                                            f"\n[SAVP REANCHOR #{len(events)} @step {step} ({trig_why})]\n"
                                        )
                                        for off in range(0, diag.attn_window_around_inject + 1):
                                            forced_capture_steps.add(step + off)

                                elif profile.reanchor_mode == "prcr_append":
                                    # PRCR comparison branch: re-append global image block via DeepStack.
                                    g0 = pool.global_slots[0]
                                    if g0.image_embeds is None:
                                        emb, ds, gthw = self._encode_crop_features(orig_image, cfg)
                                        g0.image_embeds, g0.deepstack_embeds, g0.grid_thw = emb, ds, gthw
                                    tmp_slot = CropSlot(
                                        slot_id=0,
                                        img_idx=0,
                                        crop_img=orig_image,
                                        bbox=(0.0, 0.0, 1.0, 1.0),
                                        padded_bbox=(0.0, 0.0, 1.0, 1.0),
                                        query=question,
                                        score=1.0,
                                        source="prcr_global",
                                        t_added=step,
                                        area_ratio=1.0,
                                        mounted=True,
                                        image_embeds=g0.image_embeds,
                                        deepstack_embeds=g0.deepstack_embeds,
                                        grid_thw=g0.grid_thw,
                                    )
                                    m_emb, m_pos, n_rope, v_mask, ds_cat, img_rel, _ = (
                                        self._build_visual_mount_chunk(
                                            slots=[tmp_slot],
                                            cue_text=savp_cfg.mount_cue_text,
                                            start_rope_pos=int(round(cur_rope)),
                                        )
                                    )
                                    chunk_len = int(m_emb.shape[1])
                                    kv_before_mount = kv_len
                                    if tracer is not None:
                                        tracer.capture_active = False
                                    cur_logits, past_kv = self._forward_lm_chunk(
                                        inputs_embeds=m_emb,
                                        position_ids=m_pos,
                                        past_key_values=past_kv,
                                        kv_len=kv_before_mount,
                                        visual_pos_masks=v_mask,
                                        deepstack_visual_embeds=ds_cat,
                                    )
                                    kv_len = kv_before_mount + chunk_len
                                    cur_rope = float(n_rope)
                                    span_tracker.append_injected(chunk_len, image_rel_indices=img_rel)
                                    verify_cache_span_invariant(past_kv, span_tracker)
                                    mrope_reanchors += 1
                                    events.append({
                                        "injection_idx": len(events),
                                        "step": step,
                                        "kv_start": kv_before_mount,
                                        "kv_end": kv_len,
                                        "chunk_len": chunk_len,
                                        "image_tokens": len(img_rel),
                                        "mode": "savp_prcr_append",
                                        "trigger": trig_why,
                                    })
                                    next_token = _sample_next_token(
                                        cur_logits,
                                        temperature=gen_cfg.temperature,
                                        top_p=gen_cfg.top_p,
                                        top_k=gen_cfg.top_k,
                                        generator=sample_gen,
                                    )
                                    if next_token in self.eos_ids:
                                        break

                    # Commit current next_token and step LM forward by 1 token.
                    generated_ids.append(next_token)
                    pending_ids.append(next_token)
                    steps_since_trigger += 1

                    just_closed_think = False
                    if in_think:
                        if _is_think_end_candidate(next_token):
                            in_think = False
                            think_end_step = step
                            just_closed_think = True
                            forced_capture_steps.add(step)
                    else:
                        answer_step_count += 1

                    span_tracker.append_generated(1, in_think=(in_think or just_closed_think))

                    want_capture = (
                        tracer is not None
                        and (
                            step in forced_capture_steps
                            or step % diag.attn_every == 0
                            or step == cap - 1
                        )
                    )
                    want_spatial = (
                        want_capture
                        and diag.save_spatial_maps
                        and grid_hw is not None
                        and (
                            step == 0
                            or step in forced_capture_steps
                            or step % spatial_interval == 0
                            or step == cap - 1
                        )
                    )

                    tok_embeds = self._embed_tokens(
                        torch.tensor([[next_token]], dtype=torch.long, device=self.device)
                    )
                    pos_ids = make_contiguous_1d_mrope_positions(
                        int(round(cur_rope)), 1, device=self.device
                    )
                    sink_masked = pool.all_sink_masked_indices()
                    attn_mask_override = (
                        build_4d_additive_mask(
                            kv_len + 1,
                            device=self.device,
                            dtype=tok_embeds.dtype,
                            masked_indices=sink_masked,
                        )
                        if sink_masked else None
                    )

                    if tracer is not None:
                        tracer.clear_step_buffer()
                        tracer.capture_active = want_capture

                    kv_len_before = kv_len
                    cur_logits, past_kv = self._forward_lm_chunk(
                        inputs_embeds=tok_embeds,
                        position_ids=pos_ids,
                        past_key_values=past_kv,
                        kv_len=kv_len_before,
                        attention_mask_override=attn_mask_override,
                        use_cache=True,
                    )
                    kv_len = kv_len_before + 1
                    cur_rope += 1.0

                    if tracer is not None and want_capture:
                        tracer.capture_active = False
                        phase = "think" if (in_think or just_closed_think) else "answer"
                        if any(
                            ev["step"] <= step <= ev["step"] + diag.attn_window_around_inject
                            for ev in events
                        ):
                            phase = "post_lookback"
                        tracer.commit_step(
                            step=step,
                            phase=phase,
                            span_tracker=span_tracker,
                            grid_hw=grid_hw,
                            capture_spatial=want_spatial,
                            spatial_max_snapshots=diag.spatial_max_snapshots,
                        )

                    # Probe the next prediction before sampling. Only the distribution
                    # actually used for decoding enters the tracker on the next step.
                    next_z = None
                    if ((condition == "savp_static" or entropy_mode) and in_think
                            and first_spike is None and entropy_tracker.warmed_up):
                        h = _logits_entropy(cur_logits)
                        next_z = entropy_tracker.preview_z(h)
                        if next_z > savp_cfg.z_trig:
                            first_spike = dict(prediction_step=step+1, entropy=h, z=next_z)
                    look_again = False
                    if reflection and in_think and replay.signal_step is None:
                        look_again = reflection.feed(self.tokenizer.decode([next_token]))
                    if (condition in ("replay_rebuild", "replay_rebuild_all") and first_spike and not decision
                            and (crop_plan.box or condition == "replay_rebuild_all")
                            and in_think and len(generated_ids) < cap):
                        prior = cur_logits
                        cur_logits, past_kv, end, _, meta = self._view_forward(
                            inputs, generated_ids, [], [], int(cur_rope), savp_cfg.replay_verify)
                        if int(past_kv.get_seq_length()) != kv_len or end != int(cur_rope):
                            raise ValueError("Control changed KV length or position")
                        decision = dict(action="rebuild", committed=len(generated_ids),
                                        delta=self._compare_logits(prior, cur_logits), **meta)
                        replay.signal_step = step
                        replay.skip_reason = "control"
                    if (condition in REGROUND and in_think and not decision and
                            len(generated_ids) < cap and (crop_plan.box or crop_plan.reason in RECOVER)):
                        prefix = self.tokenizer.decode(generated_ids)
                        identity = bool(IDENTITY.search(clauses(prefix)))
                        spike = next_z is not None and next_z > savp_cfg.z_trig
                        # Late policy waits for an actual identity cue, except when A is missing.
                        if condition == "replay_late" and crop_plan.box:
                            spike = identity
                            next_z = None
                        if spike and spec.targets:
                            decision = dict(committed=len(generated_ids), identity=identity,
                                            trigger="identity" if condition=="replay_late" and crop_plan.box else "entropy")
                            if decision["trigger"] == "identity":
                                replay.entropy_threshold = None
                                replay.reflection = True
                                look_again = True
                            if (condition == "replay_demand" or adaptive) and crop_plan.box and not identity:
                                decision.update(reason="use_pool", calls=0)
                            else:
                                req = request_for(spec, question, prefix, static=condition=="replay_search")
                                if condition == "replay_r2" or adaptive:
                                    req, decision["branch"] = model_request(
                                        self, orig_image, question, prefix, req, gen_cfg)
                                replacement, trace = reground(searcher, planner, orig_image, spec,
                                                              crop_plan, initial_candidates, req)
                                decision.update(trace)
                                saliency_calls += trace["calls"]
                                if replacement:
                                    replay.crop_tokens = replacement.crop_tokens
                                if adaptive and replay.crop_tokens:
                                    from .views import compressed_global
                                    ip = self.processor.image_processor
                                    unit = ip.patch_size * ip.merge_size
                                    small = compressed_global(orig_image, 512, unit)
                                    replay.global_tokens = small.width * small.height // unit**2
                                    use_global = True
                    if replay and replay.after_commit(
                        look_again=look_again,
                        next_z=next_z,
                        step=step, thinking=in_think,
                        remaining_context=self._lang.config.max_position_embeddings - kv_len,
                        remaining_generation=cap - len(generated_ids),
                    ):
                        before = int(past_kv.get_seq_length())
                        if before != kv_len or before != span_tracker.total_len:
                            raise ValueError("Replay prefix length mismatch")
                        meta = {}
                        label = "A"
                        if multi:
                            images_to_add = [small or orig_image] if use_global else []
                            kinds = ["small" if small else "G"] if use_global else []
                            if not replay.global_only:
                                if replacement:
                                    local = replacement.slot(orig_image).crop_img
                                    label = "new"
                                    meta.update(view_box=replacement.box, reason="regrounded")
                                else:
                                    local = static_crops[0]
                                if semantic and not use_global:
                                    prefix = self.tokenizer.decode(generated_ids)
                                    req = request_for(spec, question, prefix, static=condition=="replay_s1")
                                    label, scores = semantic.select(req.query)
                                    local = views[label][1]
                                    decision.update(query=req.query, scores=scores, selected=label,
                                                    committed=len(generated_ids), feature_ms=feature_ms)
                                    meta.update(view_box=views[label][0], available=list(views))
                                elif views and use_pool:
                                    from .views import choose_view
                                    label, reason = choose_view(views, self.tokenizer.decode(generated_ids), question)
                                    local = views[label][1]
                                    meta.update(reason=reason, view_box=views[label][0], available=list(views))
                                images_to_add.append(local)
                                kinds.append(label)
                            label = "+".join(kinds)
                            cur_logits, past_kv, end, spans, info = self._view_forward(
                                inputs, generated_ids, images_to_add, kinds, int(cur_rope), savp_cfg.replay_verify)
                            meta.update(info, views=kinds)
                        else:
                            block, positions, end, mask, layers, indices, _ = self._build_visual_mount_chunk(
                                slots=[pool.slots[0]], cue_text="", start_rope_pos=int(cur_rope))
                            if savp_cfg.replay_recompute:
                                cur_logits, past_kv = self._recompute_replay(inputs, generated_ids, positions, end)
                            else:
                                cur_logits, past_kv = self._forward_lm_chunk(
                                    inputs_embeds=block, position_ids=positions, past_key_values=past_kv,
                                    kv_len=before, visual_pos_masks=mask, deepstack_visual_embeds=layers)
                            spans = [[indices[0], indices[-1]+1]]
                            meta["deepstack_layers"] = len(layers)
                            if savp_cfg.replay_verify:
                                meta["verification"] = self._verify_replay(inputs, generated_ids, cur_logits)
                        kv_len = int(past_kv.get_seq_length())
                        replay.confirm(step, kv_len - before)
                        for a, b in spans:
                            span_tracker.append_injected(b-a+2, image_rel_indices=list(range(1, b-a+1)))
                        absolute = [[before+a, before+b] for a, b in spans]
                        events.append(dict(
                            mode=condition, trigger=decision.get("trigger", "entropy") if multi else condition.removeprefix("replay_"),
                            recomputed=savp_cfg.replay_recompute, injection_idx=0, step=step,
                            committed_tokens=len(generated_ids), kv_start=before, kv_end=kv_len,
                            chunk_len=kv_len-before, image_tokens=replay.visual_tokens,
                            image_spans=absolute, image_span=absolute[0] if len(spans)==1 else None,
                            rope_start=int(cur_rope), rope_end=end, **meta,
                        ))
                        cur_rope = float(end)
                        ref_count += 1
                        trigger_reasons.append(events[-1]["trigger"])
                        annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
                        pending_ids.clear()
                        annotated_parts.append(f"\n[REPLAY {label} @step {step}]\n")

                    # C. Answer-Step Pool Contrastive Decoding (APCD)
                    if (
                        profile.use_apcd
                        and not in_think
                        and answer_step_count <= savp_cfg.apcd_max_answer_tokens
                        and savp_cfg.apcd_alpha > 0.0
                    ):
                        all_vis = pool.all_visual_kv_indices(span_tracker)
                        if all_vis:
                            zf = cur_logits.float()
                            probs = torch.softmax(zf, dim=-1)
                            max_p = float(probs.max().item())
                            beta = savp_cfg.apcd_beta
                            if beta > 0.0 and max_p > (1.0 / (1.0 + beta)):
                                apcd_skipped_singleton_steps += 1
                                cutoff = beta * probs.max(dim=-1, keepdim=True).values
                                cur_logits = torch.where(probs >= cutoff, zf, torch.full_like(zf, float("-inf")))
                            else:
                                blind_mask = build_4d_additive_mask(
                                    kv_len_before + 1,
                                    device=tok_embeds.device,
                                    dtype=tok_embeds.dtype,
                                    masked_indices=all_vis,
                                )
                                ro_cache = make_readonly_cache_view(past_kv, visible_len=kv_len_before)
                                prev_tracer = tracer.capture_active if tracer is not None else False
                                if tracer is not None:
                                    tracer.capture_active = False
                                try:
                                    logits_blind, _ = self._forward_lm_chunk(
                                        inputs_embeds=tok_embeds,
                                        position_ids=pos_ids,
                                        past_key_values=ro_cache,
                                        kv_len=kv_len_before,
                                        attention_mask_override=blind_mask,
                                        use_cache=False,
                                    )
                                finally:
                                    if tracer is not None:
                                        tracer.capture_active = prev_tracer
                                guided = apply_vcd_safety_valve(
                                    cur_logits,
                                    logits_blind,
                                    alpha=savp_cfg.apcd_alpha,
                                    beta=beta,
                                )
                                apcd_applied_steps += 1
                                if int(torch.argmax(zf, dim=-1).item()) != int(torch.argmax(guided, dim=-1).item()):
                                    apcd_flip_argmax_steps += 1
                                cur_logits = guided

                    next_token = _sample_next_token(
                        cur_logits,
                        temperature=gen_cfg.temperature,
                        top_p=gen_cfg.top_p,
                        top_k=gen_cfg.top_k,
                        generator=sample_gen,
                    )
                else:
                    hit_max_tokens = True

            if pending_ids:
                annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
            output_text = _decode_keep_think(self.tokenizer, generated_ids)
            annotated_text = "".join(annotated_parts)
            trace_records = list(tracer.records) if tracer is not None else []
            spatial_snaps = list(tracer.spatial_snapshots) if tracer is not None else []
        finally:
            if tracer is not None:
                tracer.remove()

        static_cnt = sum(1 for s in pool.slots if s.mounted and s.t_added == 0)
        dyn_cnt = sum(1 for s in pool.slots if s.mounted and s.t_added > 0)
        extra = {
            "savp_condition": condition,
            "visual_token_counts": visual_counts,
            "prefill_ms": round(prefill_ms, 3),
            "vision_ms": round(vision_ms, 3) if vision_ms is not None else None,
            "saliency_backend": profile.saliency_backend,
            "early_stopped": early_stopped,
            "early_stop_reason": early_stop_reason,
            "warmup_mu0": round(entropy_tracker.mu0, 4),
            "warmup_sigma0": round(entropy_tracker.sigma0, 4),
            "max_entropy_z": round(max_entropy_z, 4),
            "min_recent_mu_ratio": round(min_recent_mu_ratio, 4),
            "triggers_fired": ref_count,
            "trigger_reasons": trigger_reasons,
            "static_crops_mounted": static_cnt,
            "dynamic_crops_mounted": dyn_cnt,
            "total_pool_slots": len(pool.slots),
            "pool_slot_meta": pool.to_meta_list(),
            "context_resets": context_resets,
            "context_tokens_pruned": context_tokens_pruned,
            "sink_mode": profile.sink_mode,
            "sink_detected_count": sink_detected_count,
            "sink_dropped_frac": sink_dropped_frac,
            "reanchor_mode": profile.reanchor_mode,
            "mrope_reanchors": mrope_reanchors,
            "apcd_applied_steps": apcd_applied_steps,
            "apcd_skipped_singleton_steps": apcd_skipped_singleton_steps,
            "apcd_flip_argmax_steps": apcd_flip_argmax_steps,
            "crop_cache_hit": crop_cache_hit,
            "saliency_calls": saliency_calls,
            "saliency_latency_ms": round(saliency_latency_ms, 2),
        }
        if condition == "savp_static" or replay:
            extra["first_spike"] = first_spike
            extra["decoded_ids"] = generated_ids
            extra["prefix_token_ids"] = generated_ids[:FIXED_TOKENS]
            extra["crop_rgb_sha256"] = hashlib.sha256(static_crops[0].tobytes()).hexdigest() if static_crops else None
        if replay:
            if replay.inserted_step is None and replay.skip_reason is None:
                replay.skip_reason = "generation_limit" if hit_max_tokens else "eos"
            if condition in EXPERIMENTS:
                extra["decision"] = decision
            extra["replay"] = asdict(replay)
            extra["replay_visual_tokens"] = replay.visual_tokens if events else 0
            extra["replay_delimiter_tokens"] = replay.delimiters if events else 0
        diag_res = DiagRunResult(
            output_text=output_text,
            annotated_text=annotated_text,
            input_tokens=prefill_len,
            generated_tokens=len(generated_ids),
            hit_max_tokens=hit_max_tokens,
            think_end_step=think_end_step,
            n_image_runs=len(span_tracker.image_orig_runs),
            grid_hw=grid_hw,
            injection_events=events,
            attention_trace=trace_records,
            attention_summary=summarize_attention_trace(trace_records),
            spatial_snapshots=spatial_snaps,
        )
        return SavpRunResult(
            diag=diag_res,
            extra_metrics=extra,
            pool_slots=pool.to_meta_list(),
            crop_images=[(s.slot_id, s.crop_img) for s in pool.slots if s.mounted]
                        + ([(2, local)] if condition in (REGROUND | SEMANTIC) and events else []),
        )
