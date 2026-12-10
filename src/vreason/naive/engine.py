"""Unified Qwen3-VL inference engine for the five naive visual-attention interventions.

Reuses ``diagnostics.attention`` (``SpanTracker``, ``DiagnosticAttentionTracer``,
``summarize_attention_trace``) and produces standard :class:`DiagRunResult` records so all
five methods plug directly into ``python -m vreason summarize diag --plots``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

from ..diagnostics.attention import DiagnosticAttentionTracer, SpanTracker, summarize_attention_trace
from ..diagnostics.engine import (
    DiagRunResult,
    _decode_keep_think,
    _get_cache_from_output,
    _sample_next_token,
)
from .interventions import BaseIntervention


@dataclass
class NaiveRunResult:
    """Wraps standard :class:`DiagRunResult` plus intervention-specific summary metrics."""

    diag: DiagRunResult
    extra_metrics: dict[str, Any] = field(default_factory=dict)


class Qwen3VLNaiveEngine:
    """Runs Qwen3-VL with pluggable :class:`BaseIntervention` lifecycle hooks & attention tracing."""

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
        self._active_tracer: DiagnosticAttentionTracer | None = None

    def set_tracer_capture(self, active: bool) -> bool:
        """Temporarily toggle attention tracing (e.g. during blind counterfactual passes)."""
        if self._active_tracer is None:
            return False
        prev = bool(self._active_tracer.capture_active)
        self._active_tracer.capture_active = bool(active)
        return prev

    def _build_inputs(self, prompt: str, images: list[Any] | None, cfg: Any = None) -> dict[str, Any]:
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

    def _forward_lm_chunk(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        past_key_values: Any,
        kv_len: int,
        attention_mask_override: Any = None,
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

        out = self._lang(**kwargs)
        last_hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        logits = self._lm_head(last_hidden[:, -1:, :])
        new_cache = _get_cache_from_output(out)
        return logits[:, -1, :], new_cache

    def generate(
        self,
        *,
        question: str,
        images: list[Any] | None,
        cfg: Any,
        intervention: BaseIntervention | None = None,
        max_new_tokens: int | None = None,
    ) -> NaiveRunResult:
        """Run one generation episode under ``intervention`` with optional multi-depth tracing."""
        import torch

        diag = cfg.diag
        gen_cfg = cfg.generation
        cap = int(max_new_tokens if max_new_tokens is not None else gen_cfg.max_new_tokens)
        ctrl = intervention if intervention is not None else BaseIntervention()

        images_list = list(images) if images else []
        prompt = ctrl.build_prompt(
            self.processor,
            question,
            len(images_list),
            diag.system_prompt,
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
            self._active_tracer = tracer

        sample_gen = torch.Generator(device=self.device)
        sample_gen.manual_seed(int(diag.seed))

        think_end_str = cfg.model.think_end
        think_end_token_id: int | None = None
        if think_end_str:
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

        generated_ids: list[int] = []
        annotated_parts: list[str] = []
        prefix_note = ctrl.annotated_prefix()
        if prefix_note:
            annotated_parts.append(prefix_note)
        pending_ids: list[int] = []
        events: list[dict[str, Any]] = []
        forced_capture_steps: set[int] = {0}

        in_think = True
        think_end_step: int | None = None
        hit_max_tokens = False
        spatial_interval = max(1, cap // max(1, diag.spatial_max_snapshots))

        def _is_think_end_candidate(cand_tok: int) -> bool:
            if not think_end_str:
                return False
            if think_end_token_id is not None:
                return cand_tok == think_end_token_id
            probe = self.tokenizer.decode(generated_ids[-15:] + [cand_tok], skip_special_tokens=False)
            return think_end_str in probe

        try:
            with torch.no_grad():
                if tracer is not None:
                    tracer.capture_active = False
                if hasattr(self._core, "rope_deltas"):
                    self._core.rope_deltas = None

                prefill_out = self.model(**inputs, use_cache=True)
                past_kv = _get_cache_from_output(prefill_out)
                rope_deltas = getattr(self._core, "rope_deltas", None) if grid_thw is not None else None
                prefill_rope_pos = prefill_len + (
                    int(rope_deltas.reshape(-1)[0].item()) if rope_deltas is not None else 0
                )
                cur_rope = float(prefill_rope_pos)
                kv_len = prefill_len

                # Register intervention hooks AFTER tracer so hook priority is strictly deterministic.
                ctrl.setup(
                    engine=self,
                    span_tracker=span_tracker,
                    prefill_len=prefill_len,
                    prefill_rope_pos=prefill_rope_pos,
                    grid_hw=grid_hw,
                    past_kv=past_kv,
                )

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

                    cand_is_think_end = in_think and _is_think_end_candidate(next_token)
                    kv_len, cur_rope, step_events = ctrl.on_before_step(
                        step=step,
                        in_think=in_think,
                        is_think_end_candidate=cand_is_think_end,
                        kv_len=kv_len,
                        cur_rope=cur_rope,
                        past_kv=past_kv,
                        span_tracker=span_tracker,
                        engine=self,
                    )
                    if step_events:
                        if pending_ids:
                            annotated_parts.append(_decode_keep_think(self.tokenizer, pending_ids))
                            pending_ids.clear()
                        for ev in step_events:
                            events.append(ev)
                            annotated_parts.append(
                                f"\n[EVENT #{ev.get('injection_idx', len(events)) + 1} @step {step} "
                                f"({ev.get('trigger', '')}) {ev.get('mode', ctrl.name)}]\n"
                            )
                        for offset in range(0, diag.attn_window_around_inject + 1):
                            forced_capture_steps.add(step + offset)

                    generated_ids.append(next_token)
                    pending_ids.append(next_token)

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
                    pos_ids = ctrl.get_step_position_ids(
                        step=step,
                        in_think=(in_think or just_closed_think),
                        cur_rope=cur_rope,
                        device=self.device,
                    )
                    attn_mask_override = ctrl.get_step_attention_mask(
                        step=step,
                        in_think=(in_think or just_closed_think),
                        total_len=kv_len + 1,
                        span_tracker=span_tracker,
                        device=self.device,
                        dtype=tok_embeds.dtype,
                    )

                    if tracer is not None:
                        tracer.clear_step_buffer()
                        tracer.capture_active = want_capture

                    kv_len_before = kv_len
                    logits_1, past_kv = self._forward_lm_chunk(
                        inputs_embeds=tok_embeds,
                        position_ids=pos_ids,
                        past_key_values=past_kv,
                        kv_len=kv_len_before,
                        attention_mask_override=attn_mask_override,
                        use_cache=True,
                    )
                    kv_len = kv_len_before + 1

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

                    logits_1 = ctrl.on_after_forward(
                        step=step,
                        in_think=in_think,
                        tok_embeds=tok_embeds,
                        pos_ids=pos_ids,
                        logits_full=logits_1,
                        past_kv=past_kv,
                        kv_len_before=kv_len_before,
                        span_tracker=span_tracker,
                        engine=self,
                    )

                    cur_rope = ctrl.advance_rope(
                        step=step,
                        in_think=(in_think or just_closed_think),
                        cur_rope=cur_rope,
                    )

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
            extra = ctrl.extra_metrics()
        finally:
            ctrl.cleanup()
            self._active_tracer = None
            if tracer is not None:
                tracer.remove()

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
        return NaiveRunResult(diag=diag_res, extra_metrics=extra)
