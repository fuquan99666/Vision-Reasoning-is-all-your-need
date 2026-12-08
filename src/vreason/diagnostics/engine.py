"""Unified Qwen3-VL diagnostic inference & periodic injection engine.

Handles all 9 diagnostic requirements on ``Qwen3-VL-8B-Thinking``:
  - Standard / no-image / perturbed / occluded / repeated-image prefills (Exp 2, 3, 4)
  - Incremental KV-cache decoding with exact 3D MRoPE position tracking
  - Mid-CoT periodic injection (Exp 5, 6, 7, 8):
      * ``periodic_text``            — reflection prompt text tokens
      * ``periodic_vision``          — cached ViT embeddings + DeepStack features
      * ``periodic_vision_text``     — cached vision block + reflection prompt (order configurable)
      * ``periodic_random_gaussian`` — continuous Gaussian embeddings matched to image embed stats
      * ``periodic_random_tokens``   — equal-length random vocabulary token IDs
  - On-demand shallow/mid/deep attention tracing & 2D spatial snapshots (Exp 9)
  - Question-conditioned self-attention saliency extraction (Exp 3)

Compatible with both ``transformers==4.57.1`` (``past_key_values``, tuple return
from ``get_image_features``) and ``transformers>=5.x`` (``cache``,
``BaseModelOutputWithDeepstackFeatures``).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .attention import DiagnosticAttentionTracer, SpanTracker, summarize_attention_trace


@dataclass
class VisionCache:
    """Cached single-image ViT representations reused across periodic injections."""

    image_embeds: Any  # torch.Tensor (N_img, hidden_size)
    deepstack_embeds: list[Any]  # list[torch.Tensor (N_img, hidden_size)]
    grid_thw: Any  # torch.Tensor (3,) -> (T, H_p, W_p)
    merged_hw: tuple[int, int]
    spatial_merge_size: int
    embed_mean: float
    embed_std: float
    channel_mean: Any  # torch.Tensor (hidden_size,)
    channel_std: Any  # torch.Tensor (hidden_size,)


@dataclass
class DiagRunResult:
    """Full output bundle returned by :meth:`Qwen3VLDiagnosticEngine.generate`."""

    output_text: str
    annotated_text: str
    input_tokens: int
    generated_tokens: int
    hit_max_tokens: bool
    think_end_step: int | None
    n_image_runs: int
    grid_hw: tuple[int, int] | None
    injection_events: list[dict[str, Any]] = field(default_factory=list)
    attention_trace: list[dict[str, Any]] = field(default_factory=list)
    attention_summary: dict[str, Any] = field(default_factory=dict)
    spatial_snapshots: list[dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- pure MRoPE position helpers

def make_1d_mrope_positions(start_pos: int, length: int, device=None):
    """Build 3-axis MRoPE ``position_ids`` of shape ``(3, 1, length)`` for text/1D tokens."""
    import torch

    seq = torch.arange(start_pos, start_pos + length, dtype=torch.long, device=device)
    return seq.view(1, 1, -1).expand(3, 1, -1).clone()


def make_vision_3d_positions(
    start_pos: int,
    grid_thw: tuple[int, int, int] | list[int] | Any,
    spatial_merge_size: int = 2,
    device=None,
) -> tuple[Any, int]:
    """Compute exact Qwen3-VL 3D MRoPE positions ``(3, 1, N_img)`` and next logical position.

    Mirrors ``Qwen3VLModel.get_vision_position_ids`` and ``get_rope_index``:
      ``t = start_pos + arange(T)``, ``h = start_pos + arange(H_m)``,
      ``w = start_pos + arange(W_m)``, ``next_pos = start_pos + max(H_m, W_m)``.
    """
    import torch

    if hasattr(grid_thw, "tolist"):
        t_raw, h_raw, w_raw = [int(x) for x in grid_thw.tolist()[:3]]
    else:
        t_raw, h_raw, w_raw = [int(x) for x in grid_thw[:3]]

    llm_t = max(1, t_raw)
    llm_h = max(1, h_raw // spatial_merge_size)
    llm_w = max(1, w_raw // spatial_merge_size)

    pos_t = torch.arange(llm_t, dtype=torch.long, device=device) + start_pos
    pos_h = torch.arange(llm_h, dtype=torch.long, device=device) + start_pos
    pos_w = torch.arange(llm_w, dtype=torch.long, device=device) + start_pos
    t_grid, h_grid, w_grid = torch.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
    pos_3d = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, 1, -1)
    next_pos = start_pos + max(llm_h, llm_w)
    return pos_3d, next_pos


def make_vision_block_positions(
    start_pos: int,
    grid_thw: tuple[int, int, int] | list[int] | Any,
    spatial_merge_size: int = 2,
    *,
    has_start_token: bool = True,
    has_end_token: bool = True,
    device=None,
) -> tuple[Any, int]:
    """Build combined MRoPE positions for ``[<|vision_start|>, image_tokens, <|vision_end|>]``."""
    import torch

    parts = []
    cur = start_pos
    if has_start_token:
        parts.append(make_1d_mrope_positions(cur, 1, device=device))
        cur += 1
    vis_pos, cur = make_vision_3d_positions(cur, grid_thw, spatial_merge_size, device=device)
    parts.append(vis_pos)
    if has_end_token:
        parts.append(make_1d_mrope_positions(cur, 1, device=device))
        cur += 1
    return torch.cat(parts, dim=2), cur


# --------------------------------------------------------------------------- transformers version adapters

def _get_cache_from_output(output):
    if hasattr(output, "past_key_values") and output.past_key_values is not None:
        return output.past_key_values
    return getattr(output, "cache", None)


def _extract_image_and_deepstack(vision_out) -> tuple[Any, list[Any]]:
    """Normalize ``get_image_features`` outputs across transformers 4.57.x and 5.x."""
    if hasattr(vision_out, "pooler_output"):
        embeds = vision_out.pooler_output
        ds = getattr(vision_out, "deepstack_features", None) or []
    elif isinstance(vision_out, tuple) and len(vision_out) >= 2:
        embeds, ds = vision_out[0], vision_out[1]
    else:
        embeds, ds = vision_out, []

    import torch

    if isinstance(embeds, (list, tuple)):
        img_tensor = torch.cat(list(embeds), dim=0)
    else:
        img_tensor = embeds

    ds_list: list[Any] = []
    for feat in ds or []:
        if isinstance(feat, (list, tuple)):
            ds_list.append(torch.cat(list(feat), dim=0))
        else:
            ds_list.append(feat)
    return img_tensor, ds_list


def _decode_keep_think(tokenizer, ids: list[int]) -> str:
    """Decode generated tokens while keeping ``<think>``/``</think>`` intact."""
    text = tokenizer.decode(ids, skip_special_tokens=False)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|pad|>"):
        text = text.replace(tok, "")
    return text.strip()


def _sample_next_token(
    logits,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    generator=None,
) -> int:
    import torch

    # logits shape: (1, vocab_size)
    row = logits[0].float()
    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(row).item())

    row = row / float(temperature)
    if top_k and top_k > 0 and top_k < row.shape[-1]:
        top_vals, _ = torch.topk(row, top_k)
        cutoff = top_vals[-1]
        row = torch.where(row < cutoff, torch.full_like(row, float("-inf")), row)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(row, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove_mask = cumprobs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        indices_to_remove = sorted_indices[remove_mask]
        row = row.clone()
        row[indices_to_remove] = float("-inf")
    probs = torch.softmax(row, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits[0]).item())
    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())


# --------------------------------------------------------------------------- prompt builder

def build_single_turn_prompt(
    processor,
    question: str,
    n_images: int,
    system_prompt: str | None = None,
) -> str:
    """Construct a ChatML single-turn prompt with ``n_images`` image slots."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": question})
    messages.append({"role": "user", "content": content})
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# --------------------------------------------------------------------------- main engine

class Qwen3VLDiagnosticEngine:
    """Runs Qwen3-VL-8B-Thinking with incremental KV-cache injections and attention tracing."""

    def __init__(self, model, processor, spec, device: str = "cuda:0") -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.spec = spec
        self.device = device

        self._core = getattr(model, "model", model)
        self._lang = getattr(self._core, "language_model", self._core)
        self._lm_head = getattr(model, "lm_head")
        self._embed_tokens = self._core.get_input_embeddings()

        # Inspect language_model.forward signature once for transformers 4.57 vs 5.x safety.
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
        self.eos_ids: set[int] = set(eos) if isinstance(eos, (list, tuple, set)) else ({int(eos)} if eos is not None else set())
        self.vocab_size = int(getattr(self.tokenizer, "vocab_size", self._embed_tokens.num_embeddings))
        self._special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])

    def _build_inputs(self, prompt: str, images: list[Any] | None, cfg=None) -> dict[str, Any]:
        import torch

        if cfg is not None and images:
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = int(cfg.generation.max_pixels)
                if hasattr(ip, "min_pixels"):
                    ip.min_pixels = int(cfg.generation.min_pixels)

        kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        inputs = self.processor(**kwargs)
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

    def _extract_vision_cache(self, inputs: dict[str, Any]) -> VisionCache | None:
        import torch

        pixel_values = inputs.get("pixel_values")
        grid_thw = inputs.get("image_grid_thw")
        if pixel_values is None or grid_thw is None:
            return None

        # Only cache the first image (even if input repeated the same image K times).
        first_thw = grid_thw[0:1]
        first_patches = int(first_thw.prod().item())
        first_pv = pixel_values[:first_patches]

        with torch.no_grad():
            vis_out = self.model.get_image_features(first_pv, first_thw)
        img_embeds, ds_list = _extract_image_and_deepstack(vis_out)
        img_embeds = img_embeds.detach()
        ds_list = [f.detach() for f in ds_list]

        h_m = max(1, int(first_thw[0, 1].item()) // self.spatial_merge_size)
        w_m = max(1, int(first_thw[0, 2].item()) // self.spatial_merge_size)
        flt = img_embeds.float()
        ch_mean = flt.mean(dim=0)
        ch_std = flt.std(dim=0).clamp_min(1e-4)

        return VisionCache(
            image_embeds=img_embeds,
            deepstack_embeds=ds_list,
            grid_thw=first_thw[0].detach(),
            merged_hw=(h_m, w_m),
            spatial_merge_size=self.spatial_merge_size,
            embed_mean=float(flt.mean().item()),
            embed_std=float(flt.std().clamp_min(1e-4).item()),
            channel_mean=ch_mean,
            channel_std=ch_std,
        )

    def _forward_lm_chunk(
        self,
        *,
        inputs_embeds,
        position_ids,
        past_key_values,
        kv_len: int,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
    ):
        import torch

        chunk_len = int(inputs_embeds.shape[1])
        total_len = kv_len + chunk_len
        attn_mask = torch.ones((1, total_len), dtype=torch.long, device=self.device)
        kwargs: dict[str, Any] = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            "position_ids": position_ids,
            "attention_mask": attn_mask,
            self._cache_kwarg: past_key_values,
            "use_cache": True,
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

    def _build_injection_chunk(
        self,
        *,
        mode: str,
        next_rope_pos: int,
        vision_cache: VisionCache | None,
        cfg,
        injection_idx: int,
        step: int,
        trigger: str,
    ) -> tuple[Any, Any, int, Any, list[Any] | None, list[int], str]:
        """Construct ``(inputs_embeds, position_ids, new_rope_pos, visual_pos_masks, deepstack, img_rel_indices, marker)``."""
        import torch

        diag = cfg.diag
        dtype = self._embed_tokens.weight.dtype
        trig_tag = "pre-</think>" if trigger == "think_end_fallback" else f"interval@{diag.inject_interval}"

        def _embed_ids(ids: list[int]):
            t = torch.tensor([ids], dtype=torch.long, device=self.device)
            return self._embed_tokens(t)

        prompt_ids = self.tokenizer(diag.inject_prompt, add_special_tokens=False).input_ids
        if not prompt_ids:
            prompt_ids = self.tokenizer("Check the image again.", add_special_tokens=False).input_ids

        if mode == "periodic_text":
            embeds = _embed_ids(prompt_ids)
            pos = make_1d_mrope_positions(next_rope_pos, len(prompt_ids), device=self.device)
            marker = (
                f"\n[LOOKBACK #{injection_idx + 1} @step {step} ({trig_tag}) "
                f"periodic_text ({len(prompt_ids)} tok)]\n{diag.inject_prompt}"
            )
            return embeds, pos, next_rope_pos + len(prompt_ids), None, None, [], marker

        if vision_cache is None:
            raise RuntimeError(f"injection mode {mode!r} requires a visual input to build vision cache")

        n_img = int(vision_cache.image_embeds.shape[0])
        v_start = _embed_ids([self.vision_start_id])
        v_end = _embed_ids([self.vision_end_id])
        v_img = vision_cache.image_embeds.unsqueeze(0).to(device=self.device, dtype=dtype)

        if mode == "periodic_vision":
            embeds = torch.cat([v_start, v_img, v_end], dim=1)
            pos, new_pos = make_vision_block_positions(
                next_rope_pos, vision_cache.grid_thw, vision_cache.spatial_merge_size, device=self.device
            )
            chunk_len = int(embeds.shape[1])
            vis_mask = torch.zeros((1, chunk_len), dtype=torch.bool, device=self.device)
            vis_mask[0, 1 : 1 + n_img] = True
            img_rel = list(range(1, 1 + n_img))
            marker = (
                f"\n[LOOKBACK #{injection_idx + 1} @step {step} ({trig_tag}) "
                f"periodic_vision ({n_img} img tok)]\n"
            )
            return embeds, pos, new_pos, vis_mask, vision_cache.deepstack_embeds, img_rel, marker

        if mode == "periodic_vision_text":
            txt_embeds = _embed_ids(prompt_ids)
            vis_embeds = torch.cat([v_start, v_img, v_end], dim=1)
            if diag.vision_text_order == "vision_first":
                vis_pos, mid_pos = make_vision_block_positions(
                    next_rope_pos, vision_cache.grid_thw, vision_cache.spatial_merge_size, device=self.device
                )
                txt_pos = make_1d_mrope_positions(mid_pos, len(prompt_ids), device=self.device)
                embeds = torch.cat([vis_embeds, txt_embeds], dim=1)
                pos = torch.cat([vis_pos, txt_pos], dim=2)
                new_pos = mid_pos + len(prompt_ids)
                img_offset = 1
            else:
                txt_pos = make_1d_mrope_positions(next_rope_pos, len(prompt_ids), device=self.device)
                mid_pos = next_rope_pos + len(prompt_ids)
                vis_pos, new_pos = make_vision_block_positions(
                    mid_pos, vision_cache.grid_thw, vision_cache.spatial_merge_size, device=self.device
                )
                embeds = torch.cat([txt_embeds, vis_embeds], dim=1)
                pos = torch.cat([txt_pos, vis_pos], dim=2)
                img_offset = len(prompt_ids) + 1

            chunk_len = int(embeds.shape[1])
            vis_mask = torch.zeros((1, chunk_len), dtype=torch.bool, device=self.device)
            vis_mask[0, img_offset : img_offset + n_img] = True
            img_rel = list(range(img_offset, img_offset + n_img))
            marker = (
                f"\n[LOOKBACK #{injection_idx + 1} @step {step} ({trig_tag}) "
                f"periodic_vision_text:{diag.vision_text_order} "
                f"({n_img} img + {len(prompt_ids)} txt tok)]\n{diag.inject_prompt}"
            )
            return embeds, pos, new_pos, vis_mask, vision_cache.deepstack_embeds, img_rel, marker

        if mode == "periodic_random_gaussian":
            # Match token count of vision block (n_img + 2) and channel-wise Gaussian statistics.
            total_rand = n_img + 2
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(diag.random_embed_seed) + injection_idx * 9973)
            z = torch.randn((1, total_rand, vision_cache.image_embeds.shape[-1]), generator=gen, dtype=torch.float32)
            mean_c = vision_cache.channel_mean.detach().cpu().view(1, 1, -1)
            std_c = vision_cache.channel_std.detach().cpu().view(1, 1, -1) * float(diag.random_embed_scale)
            embeds = (z * std_c + mean_c).to(device=self.device, dtype=dtype)
            if diag.random_embed_3d_pos:
                pos, new_pos = make_vision_block_positions(
                    next_rope_pos, vision_cache.grid_thw, vision_cache.spatial_merge_size, device=self.device
                )
            else:
                pos = make_1d_mrope_positions(next_rope_pos, total_rand, device=self.device)
                new_pos = next_rope_pos + total_rand

            vis_mask = None
            ds_rand = None
            if diag.random_embed_deepstack and vision_cache.deepstack_embeds:
                vis_mask = torch.zeros((1, total_rand), dtype=torch.bool, device=self.device)
                vis_mask[0, 1 : 1 + n_img] = True
                ds_rand = []
                for idx_d, feat in enumerate(vision_cache.deepstack_embeds):
                    g_d = torch.Generator(device="cpu")
                    g_d.manual_seed(int(diag.random_embed_seed) + injection_idx * 9973 + idx_d + 1)
                    flt = feat.float().detach().cpu()
                    r = torch.randn(flt.shape, generator=g_d) * flt.std(dim=0, keepdim=True).clamp_min(1e-4) + flt.mean(dim=0, keepdim=True)
                    ds_rand.append(r.to(device=self.device, dtype=dtype))
            marker = (
                f"\n[LOOKBACK #{injection_idx + 1} @step {step} ({trig_tag}) "
                f"periodic_random_gaussian ({total_rand} tok)]\n"
            )
            return embeds, pos, new_pos, vis_mask, ds_rand, [], marker

        if mode == "periodic_random_tokens":
            total_rand = n_img + 2
            rng = np.random.default_rng(int(diag.random_embed_seed) + injection_idx * 9973)
            # Sample non-special vocabulary IDs cleanly.
            upper = max(16, min(self.vocab_size, self._embed_tokens.num_embeddings))
            rand_ids: list[int] = []
            while len(rand_ids) < total_rand:
                cand = int(rng.integers(0, upper))
                if cand not in self._special_ids and cand != self.image_token_id:
                    rand_ids.append(cand)
            embeds = _embed_ids(rand_ids)
            pos = make_1d_mrope_positions(next_rope_pos, total_rand, device=self.device)
            marker = (
                f"\n[LOOKBACK #{injection_idx + 1} @step {step} ({trig_tag}) "
                f"periodic_random_tokens ({total_rand} tok)]\n"
            )
            return embeds, pos, next_rope_pos + total_rand, None, None, [], marker

        raise ValueError(f"unknown periodic injection mode: {mode!r}")

    def compute_self_attn_saliency(
        self,
        image,
        question: str,
        cfg,
    ) -> tuple[np.ndarray, tuple[int, int]]:
        """Extract question-conditioned 2D saliency map using Qwen3-VL's own attention.

        Runs native SDPA prefill + a single eager decode step on ``diag.saliency_layers``
        (O(L) memory even for 8K images, zero extra model weights).
        Returns ``(saliency_grid_float32_0to1, (H_m, W_m))``.
        """
        import torch

        prompt = build_single_turn_prompt(
            self.processor, question, n_images=1, system_prompt=cfg.diag.system_prompt
        )
        inputs = self._build_inputs(prompt, [image], cfg=cfg)
        grid_thw = inputs.get("image_grid_thw")
        if grid_thw is None:
            raise RuntimeError("processor did not return image_grid_thw for saliency extraction")
        h_m = max(1, int(grid_thw[0, 1].item()) // self.spatial_merge_size)
        w_m = max(1, int(grid_thw[0, 2].item()) // self.spatial_merge_size)

        input_ids_list = inputs["input_ids"][0].tolist()
        span_tracker = SpanTracker.from_prompt_ids(
            input_ids_list,
            image_token_id=self.image_token_id,
            vision_start_id=self.vision_start_id,
            vision_end_id=self.vision_end_id,
            tokenizer=self.tokenizer,
        )
        if not span_tracker.image_orig_runs:
            raise RuntimeError("no image placeholder tokens found in prompt")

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
                prefill_out = self.model(**inputs, use_cache=True)
                past_kv = _get_cache_from_output(prefill_out)
                prefill_len = int(inputs["input_ids"].shape[1])
                rope_deltas = getattr(self._core, "rope_deltas", None) if grid_thw is not None else None
                next_pos = prefill_len + (
                    int(rope_deltas.reshape(-1)[0].item()) if rope_deltas is not None else 0
                )
                first_tok = int(torch.argmax(prefill_out.logits[0, -1, :]).item())

                # Single eager decode step on saliency_layers.
                tok_embeds = self._embed_tokens(
                    torch.tensor([[first_tok]], dtype=torch.long, device=self.device)
                )
                pos_ids = make_1d_mrope_positions(next_pos, 1, device=self.device)
                tracer.clear_step_buffer()
                tracer.capture_active = True
                self._forward_lm_chunk(
                    inputs_embeds=tok_embeds,
                    position_ids=pos_ids,
                    past_key_values=past_kv,
                    kv_len=prefill_len,
                )
                tracer.capture_active = False
                vecs = list(tracer._step_buf.values())
        finally:
            tracer.remove()

        if not vecs:
            return np.ones((h_m, w_m), dtype=np.float32), (h_m, w_m)

        mean_vec = np.mean(vecs, axis=0)
        smap = span_tracker.extract_spatial_map(mean_vec, (h_m, w_m), copy_idx=0)
        if smap is None:
            return np.ones((h_m, w_m), dtype=np.float32), (h_m, w_m)
        smin, smax = float(smap.min()), float(smap.max())
        if smax > smin + 1e-8:
            smap = (smap - smin) / (smax - smin)
        return smap.astype(np.float32), (h_m, w_m)

    def generate(
        self,
        *,
        question: str,
        images: list[Any] | None,
        cfg,
        inject_mode: str = "baseline",
        max_new_tokens: int | None = None,
    ) -> DiagRunResult:
        """Run one diagnostic generation episode with optional periodic injection & tracing."""
        import torch

        diag = cfg.diag
        gen_cfg = cfg.generation
        cap = int(max_new_tokens if max_new_tokens is not None else gen_cfg.max_new_tokens)

        images_list = list(images) if images else []
        prompt = build_single_turn_prompt(
            self.processor, question, n_images=len(images_list), system_prompt=diag.system_prompt
        )
        inputs = self._build_inputs(prompt, images_list if images_list else None, cfg=cfg)
        prefill_len = int(inputs["input_ids"].shape[1])

        grid_thw = inputs.get("image_grid_thw")
        grid_hw: tuple[int, int] | None = None
        if grid_thw is not None and grid_thw.shape[0] >= 1:
            grid_hw = (
                max(1, int(grid_thw[0, 1].item()) // self.spatial_merge_size),
                max(1, int(grid_thw[0, 2].item()) // self.spatial_merge_size),
            )

        need_vision_cache = inject_mode in (
            "periodic_vision",
            "periodic_vision_text",
            "periodic_random_gaussian",
            "periodic_random_tokens",
        )
        vision_cache = self._extract_vision_cache(inputs) if need_vision_cache else None

        span_tracker = SpanTracker.from_prompt_ids(
            inputs["input_ids"][0].tolist(),
            image_token_id=self.image_token_id,
            vision_start_id=self.vision_start_id,
            vision_end_id=self.vision_end_id,
            tokenizer=self.tokenizer,
        )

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

        think_end_str = cfg.model.think_end
        think_end_token_id: int | None = None
        if think_end_str:
            cid = self.tokenizer.convert_tokens_to_ids(think_end_str) if hasattr(self.tokenizer, "convert_tokens_to_ids") else None
            if isinstance(cid, int) and cid >= 0:
                think_end_token_id = cid
            else:
                enc = self.tokenizer(think_end_str, add_special_tokens=False).input_ids
                if len(enc) == 1:
                    think_end_token_id = int(enc[0])

        generated_ids: list[int] = []
        annotated_parts: list[str] = []
        pending_ids: list[int] = []
        injection_events: list[dict[str, Any]] = []
        forced_capture_steps: set[int] = {0}

        in_think = True
        think_end_step: int | None = None
        hit_max_tokens = False
        injections_done = 0
        tokens_since_inject = 0
        spatial_interval = max(1, cap // max(1, diag.spatial_max_snapshots))

        def _is_think_end_candidate(cand_tok: int) -> bool:
            if not think_end_str:
                return False
            if think_end_token_id is not None:
                return cand_tok == think_end_token_id
            probe = self.tokenizer.decode(generated_ids[-15:] + [cand_tok], skip_special_tokens=False)
            return think_end_str in probe

        def _run_injection(step_idx: int, trigger: str, cur_rope: int, cur_kv: int, cur_past_kv):
            nonlocal injections_done, tokens_since_inject
            if pending_ids:
                annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
                pending_ids.clear()
            (
                inj_embeds,
                inj_pos,
                new_rope_pos,
                vis_mask,
                ds_embeds,
                img_rel,
                marker,
            ) = self._build_injection_chunk(
                mode=inject_mode,
                next_rope_pos=cur_rope,
                vision_cache=vision_cache,
                cfg=cfg,
                injection_idx=injections_done,
                step=step_idx,
                trigger=trigger,
            )
            chunk_len = int(inj_embeds.shape[1])
            kv_start = cur_kv
            if tracer is not None:
                tracer.capture_active = False
            logits_post, new_past_kv = self._forward_lm_chunk(
                inputs_embeds=inj_embeds,
                position_ids=inj_pos,
                past_key_values=cur_past_kv,
                kv_len=cur_kv,
                visual_pos_masks=vis_mask,
                deepstack_visual_embeds=ds_embeds,
            )
            new_kv = cur_kv + chunk_len
            span_tracker.append_injected(chunk_len, image_rel_indices=img_rel)
            annotated_parts.append(marker)
            injection_events.append({
                "injection_idx": injections_done,
                "step": step_idx,
                "kv_start": kv_start,
                "kv_end": new_kv,
                "chunk_len": chunk_len,
                "image_tokens": len(img_rel),
                "mode": inject_mode,
                "trigger": trigger,
            })
            injections_done += 1
            tokens_since_inject = 0
            return logits_post, new_past_kv, new_rope_pos, new_kv

        try:
            with torch.no_grad():
                if tracer is not None:
                    tracer.capture_active = False
                if hasattr(self._core, "rope_deltas"):
                    self._core.rope_deltas = None
                prefill_out = self.model(**inputs, use_cache=True)
                past_kv = _get_cache_from_output(prefill_out)
                rope_deltas = getattr(self._core, "rope_deltas", None) if grid_thw is not None else None
                next_rope_pos = prefill_len + (
                    int(rope_deltas.reshape(-1)[0].item()) if rope_deltas is not None else 0
                )
                kv_len = prefill_len
                next_token = _sample_next_token(
                    prefill_out.logits[:, -1, :],
                    temperature=gen_cfg.temperature,
                    top_p=gen_cfg.top_p,
                    top_k=gen_cfg.top_k,
                    generator=sample_gen,
                )

                for step in range(cap):
                    if next_token in self.eos_ids:
                        break

                    # Fallback lookback: if </think> is about to close before any periodic
                    # injection has fired (< inject_interval tokens), intercept </think>
                    # and inject one lookback inside <think> so the model re-examines first.
                    if (
                        inject_mode != "baseline"
                        and diag.inject_on_think_end_if_none
                        and injections_done == 0
                        and diag.max_injections > 0
                        and in_think
                        and step + 1 < cap
                        and _is_think_end_candidate(next_token)
                    ):
                        logits_inj, past_kv, next_rope_pos, kv_len = _run_injection(
                            step_idx=step,
                            trigger="think_end_fallback",
                            cur_rope=next_rope_pos,
                            cur_kv=kv_len,
                            cur_past_kv=past_kv,
                        )
                        for offset in range(0, diag.attn_window_around_inject + 1):
                            forced_capture_steps.add(step + offset)
                        next_token = _sample_next_token(
                            logits_inj,
                            temperature=gen_cfg.temperature,
                            top_p=gen_cfg.top_p,
                            top_k=gen_cfg.top_k,
                            generator=sample_gen,
                        )
                        if next_token in self.eos_ids:
                            break

                    generated_ids.append(next_token)
                    pending_ids.append(next_token)
                    tokens_since_inject += 1

                    # Detect </think> closing in incremental decoded text.
                    just_closed_think = False
                    if in_think and think_end_str:
                        if think_end_token_id is not None and next_token == think_end_token_id:
                            in_think = False
                            think_end_step = step
                            just_closed_think = True
                            forced_capture_steps.add(step)
                        else:
                            recent_text = self.tokenizer.decode(generated_ids[-16:], skip_special_tokens=False)
                            if think_end_str in recent_text:
                                in_think = False
                                think_end_step = step
                                just_closed_think = True
                                forced_capture_steps.add(step)

                    span_tracker.append_generated(1, in_think=(in_think or just_closed_think))

                    pre_inject_step = (
                        inject_mode != "baseline"
                        and injections_done < diag.max_injections
                        and tokens_since_inject == diag.inject_interval
                        and (in_think or not diag.inject_before_think_end_only)
                    )
                    want_capture = (
                        tracer is not None
                        and (
                            step in forced_capture_steps
                            or pre_inject_step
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
                            or pre_inject_step
                            or step in forced_capture_steps
                            or step % spatial_interval == 0
                            or step == cap - 1
                        )
                    )

                    tok_embeds = self._embed_tokens(
                        torch.tensor([[next_token]], dtype=torch.long, device=self.device)
                    )
                    pos_ids = make_1d_mrope_positions(next_rope_pos, 1, device=self.device)
                    if tracer is not None:
                        tracer.clear_step_buffer()
                        tracer.capture_active = want_capture

                    logits_1, past_kv = self._forward_lm_chunk(
                        inputs_embeds=tok_embeds,
                        position_ids=pos_ids,
                        past_key_values=past_kv,
                        kv_len=kv_len,
                    )
                    next_rope_pos += 1
                    kv_len += 1

                    if tracer is not None and want_capture:
                        tracer.capture_active = False
                        phase = "think" if (in_think or just_closed_think) else "answer"
                        if pre_inject_step:
                            phase = "pre_lookback"
                        elif any(ev["step"] <= step <= ev["step"] + diag.attn_window_around_inject for ev in injection_events):
                            phase = "post_lookback"
                        tracer.commit_step(
                            step=step,
                            phase=phase,
                            span_tracker=span_tracker,
                            grid_hw=grid_hw,
                            capture_spatial=want_spatial,
                            spatial_max_snapshots=diag.spatial_max_snapshots,
                        )

                    # Periodic interval lookback trigger (default every 512 tokens).
                    should_inject = (
                        inject_mode != "baseline"
                        and injections_done < diag.max_injections
                        and tokens_since_inject >= diag.inject_interval
                        and (in_think or not diag.inject_before_think_end_only)
                        and step + 1 < cap
                    )
                    if should_inject:
                        logits_1, past_kv, next_rope_pos, kv_len = _run_injection(
                            step_idx=step,
                            trigger="interval",
                            cur_rope=next_rope_pos,
                            cur_kv=kv_len,
                            cur_past_kv=past_kv,
                        )
                        for offset in range(1, diag.attn_window_around_inject + 1):
                            forced_capture_steps.add(step + offset)

                    next_token = _sample_next_token(
                        logits_1,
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

        return DiagRunResult(
            output_text=output_text,
            annotated_text=annotated_text,
            input_tokens=prefill_len,
            generated_tokens=len(generated_ids),
            hit_max_tokens=hit_max_tokens,
            think_end_step=think_end_step,
            n_image_runs=len(span_tracker.image_orig_runs),
            grid_hw=grid_hw,
            injection_events=injection_events,
            attention_trace=trace_records,
            attention_summary=summarize_attention_trace(trace_records),
            spatial_snapshots=spatial_snaps,
        )
