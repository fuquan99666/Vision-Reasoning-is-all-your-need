"""Registered vreason CLI methods for the five naive visual-attention interventions.

Methods:
  - ``naive_prompt``     : M1 — Query-Before-Image + Visual-First Prefill
  - ``naive_head_floor`` : M2 — Sink-Immune Visual-Head Relative Floor (causal_delta / value_norm)
  - ``naive_cot_window`` : M3 — StreamingLLM Pre-RoPE Hard Window (256/512/784) & Soft Bias (-1)
  - ``naive_mrope``      : M4 — MRoPE 4A Fractional Step (all / T-only 0.25) & 4B Key Refresh (N=256)
  - ``naive_vcd``        : M5 — Shared-KV Image-Masked Visual Contrastive Decoding (alpha=0.5, beta=0.1)

All five methods reuse the ``diagnostics`` dataset loaders, scoring, multi-GPU sharding,
resumable JSONL schema, and ``python -m vreason summarize diag --plots`` report pipeline.
"""

from __future__ import annotations

import dataclasses
import json
import time
from typing import Any

from ..core.method import BaseMethod, RunContext
from ..core.registry import register_method
from ..diagnostics.methods import (
    _build_record,
    _effective_cap,
    _prepare_samples,
    _resolve_output_paths,
    _safe_name,
    _save_preview_png,
    _save_spatial_npz,
    _write_run_meta,
)
from .config import parse_cot_window_condition, parse_mrope_condition
from .engine import Qwen3VLNaiveEngine
from .interventions import (
    BaseIntervention,
    CotWindowController,
    KvMaskedVCDController,
    MRoPEController,
    PromptStrategy,
    VisualHeadFloorController,
)


def _load_naive_engine(ctx: RunContext) -> Qwen3VLNaiveEngine:
    from ..core.backends import hf

    ctx.set_gpu()
    proc = hf.load_processor(ctx.model_path)
    model = hf.load_model(ctx.model_path, gpu=0)
    return Qwen3VLNaiveEngine(model, proc, ctx.spec, device=hf.device_name(0))


def _write_naive_run_meta(out_dir, ctx: RunContext, total_samples: int, shard_samples: int) -> None:
    """Write ``run_meta*.json`` including both ``diag`` and ``naive`` config sections."""
    _write_run_meta(out_dir, ctx, total_samples=total_samples, shard_samples=shard_samples)
    meta_path = out_dir / (
        f"run_meta_shard{ctx.shard_index}of{ctx.shard_count}.json"
        if ctx.shard_count > 1 else "run_meta.json"
    )
    if meta_path.exists():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        payload.setdefault("config", {})["naive"] = dataclasses.asdict(ctx.cfg.naive)
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_naive_suite(
    ctx: RunContext,
    *,
    method_name: str,
    conditions: tuple[str, ...],
    factory,
    smoke_cfg_hook=None,
) -> None:
    """Shared execution driver for all five naive methods (sharding, resume, smoke, tracing)."""
    cfg = ctx.cfg
    if cfg.runtime.smoke and smoke_cfg_hook is not None:
        cfg = smoke_cfg_hook(cfg)
        ctx = dataclasses.replace(ctx, cfg=cfg)

    diag = cfg.diag
    samples, total = _prepare_samples(ctx)
    out_dir, records_path = _resolve_output_paths(ctx)
    _write_naive_run_meta(out_dir, ctx, total_samples=total, shard_samples=len(samples))

    done = (
        ctx.done_keys(path=records_path, fields=("id", "condition"), glob="records*.jsonl")
        if cfg.runtime.resume else {}
    )
    cap = _effective_cap(ctx)
    ctx.logger.info(
        "%s model=%s benchmark=%s n=%d/%d conds=%s cap=%d",
        method_name, ctx.model_name, diag.benchmark, len(samples), total,
        list(conditions), cap,
    )

    engine = _load_naive_engine(ctx)
    mode_flag = "a" if cfg.runtime.resume else "w"
    with open(records_path, mode_flag, encoding="utf-8") as fh:
        for s_idx, sample in enumerate(samples):
            preview_file: str | None = None
            if s_idx < diag.save_visual_samples:
                preview_file = _save_preview_png(
                    sample.image, out_dir / "samples" / f"{_safe_name(sample.id)}__orig.png"
                )
            for cond_name in conditions:
                if (sample.id, cond_name) in done:
                    continue
                t0 = time.perf_counter()
                intervention: BaseIntervention = factory(cond_name, cfg)
                try:
                    run_res = engine.generate(
                        question=sample.question,
                        images=[sample.image],
                        cfg=cfg,
                        intervention=intervention,
                        max_new_tokens=cap,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate one sample/condition failure
                    ctx.logger.warning("[error] %s %s: %s", sample.id, cond_name, exc)
                    continue

                elapsed = time.perf_counter() - t0
                spatial_file = _save_spatial_npz(out_dir, sample, cond_name, run_res.diag)
                rec = _build_record(
                    sample=sample,
                    condition=cond_name,
                    model_name=ctx.model_name,
                    method=method_name,
                    res=run_res.diag,
                    cfg=cfg,
                    elapsed_s=elapsed,
                    spatial_file=spatial_file,
                    preview_file=preview_file,
                    extra=run_res.extra_metrics,
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                ctx.logger.info(
                    "%s %s score=%.0f tok=%d trunc=%s %.1fs",
                    sample.id, cond_name, rec["score"], rec["generated_tokens"],
                    rec["truncated"], elapsed,
                )
    ctx.logger.info("DONE -> %s", records_path)


# --------------------------------------------------------------------------- M1: naive_prompt

def _build_m1_intervention(cond_name: str, cfg: Any) -> PromptStrategy:
    naive = cfg.naive
    return PromptStrategy(
        condition=cond_name,
        reverse_input=cond_name in ("q_before_img", "q_before_img_prefill"),
        use_visual_prefill=cond_name in ("visual_prefill", "q_before_img_prefill"),
        visual_system_prompt=naive.visual_first_system_prompt,
        visual_prefill_text=naive.visual_prefill_text,
    )


@register_method("naive_prompt")
class NaivePromptMethod(BaseMethod):
    """M1: Query-Before-Image input reversal + Visual-First ``<think>`` prefill."""

    def run(self, ctx: RunContext) -> None:
        _run_naive_suite(
            ctx,
            method_name="naive_prompt",
            conditions=ctx.cfg.naive.prompt_conditions,
            factory=_build_m1_intervention,
        )


# --------------------------------------------------------------------------- M2: naive_head_floor

def _build_m2_intervention(cond_name: str, cfg: Any) -> VisualHeadFloorController:
    naive = cfg.naive
    return VisualHeadFloorController(
        mode=cond_name,
        reverse_input=naive.head_floor_reverse_input,
        top_ratio=naive.head_top_ratio,
        gamma=naive.head_relative_gamma,
        max_scale=naive.head_max_scale,
        calib_start_step=naive.head_calib_start_step,
        calib_steps=naive.head_calib_steps,
        raw_calib_steps=naive.head_raw_calib_steps,
        floor_layers=naive.head_floor_layers,
        min_baseline_mass=naive.head_min_baseline_mass,
    )


@register_method("naive_head_floor")
class NaiveHeadFloorMethod(BaseMethod):
    """M2: Sink-immune visual-head relative floor (baseline / causal_delta / value_norm)."""

    def run(self, ctx: RunContext) -> None:
        _run_naive_suite(
            ctx,
            method_name="naive_head_floor",
            conditions=ctx.cfg.naive.head_floor_conditions,
            factory=_build_m2_intervention,
        )


# --------------------------------------------------------------------------- M3: naive_cot_window

def _build_m3_intervention(cond_name: str, cfg: Any) -> CotWindowController:
    naive = cfg.naive
    spec = parse_cot_window_condition(cond_name, default_soft_bias=naive.cot_soft_bias)
    return CotWindowController(
        condition=cond_name,
        kind=spec["kind"],
        window=spec["window"],
        sink_tokens=naive.cot_sink_tokens,
        soft_bias=spec["bias"],
    )


def _smoke_m3_cfg(cfg: Any) -> Any:
    """In smoke mode (64 tokens), shrink windows so hard eviction and soft bias actually trigger."""
    naive_smoke = dataclasses.replace(
        cfg.naive,
        cot_window_conditions=("baseline", "hard_w16", "soft_w16_b1"),
    )
    diag_smoke = dataclasses.replace(cfg.diag, attn_every=8)
    sections = dict(cfg.sections)
    sections["naive"] = naive_smoke
    sections["diag"] = diag_smoke
    return dataclasses.replace(cfg, sections=sections)


@register_method("naive_cot_window")
class NaiveCotWindowMethod(BaseMethod):
    """M3: StreamingLLM Pre-RoPE hard CoT window (256/512/784) & soft -1 logit bias (W=512)."""

    def run(self, ctx: RunContext) -> None:
        _run_naive_suite(
            ctx,
            method_name="naive_cot_window",
            conditions=ctx.cfg.naive.cot_window_conditions,
            factory=_build_m3_intervention,
            smoke_cfg_hook=_smoke_m3_cfg,
        )


# --------------------------------------------------------------------------- M4: naive_mrope

def _build_m4_intervention(cond_name: str, cfg: Any) -> MRoPEController:
    naive = cfg.naive
    spec = parse_mrope_condition(cond_name)
    return MRoPEController(
        condition=cond_name,
        kind=spec["kind"],
        delta=float(spec.get("delta", 0.25)),
        scale_think_only=naive.mrope_scale_think_only,
        refresh_interval=int(spec.get("interval", 256)),
        refresh_offset=naive.mrope_refresh_offset,
        refresh_on_think_end_if_none=naive.mrope_refresh_on_think_end_if_none,
        max_refreshes=naive.mrope_max_refreshes,
    )


def _smoke_m4_cfg(cfg: Any) -> Any:
    """In smoke mode (64 tokens), test fractional steps + short-interval refresh so all paths run."""
    naive_smoke = dataclasses.replace(
        cfg.naive,
        mrope_conditions=("baseline", "scale_all_025", "scale_t_025", "refresh_img_16"),
    )
    diag_smoke = dataclasses.replace(cfg.diag, attn_every=8)
    sections = dict(cfg.sections)
    sections["naive"] = naive_smoke
    sections["diag"] = diag_smoke
    return dataclasses.replace(cfg, sections=sections)


@register_method("naive_mrope")
class NaiveMRoPEMethod(BaseMethod):
    """M4: MRoPE 4A fractional step (all / T-only 0.25) & 4B in-place image Key refresh (N=256)."""

    def run(self, ctx: RunContext) -> None:
        _run_naive_suite(
            ctx,
            method_name="naive_mrope",
            conditions=ctx.cfg.naive.mrope_conditions,
            factory=_build_m4_intervention,
            smoke_cfg_hook=_smoke_m4_cfg,
        )


# --------------------------------------------------------------------------- M5: naive_vcd

def _build_m5_intervention(cond_name: str, cfg: Any) -> KvMaskedVCDController:
    naive = cfg.naive
    return KvMaskedVCDController(
        condition=cond_name,
        alpha=naive.vcd_alpha,
        beta=naive.vcd_beta,
        lossless_skip=naive.vcd_lossless_skip,
        entropy_threshold=naive.vcd_entropy_threshold,
    )


@register_method("naive_vcd")
class NaiveVCDMethod(BaseMethod):
    """M5: Shared-KV image-masked Visual Contrastive Decoding (alpha=0.5, beta=0.1 safety valve)."""

    def run(self, ctx: RunContext) -> None:
        _run_naive_suite(
            ctx,
            method_name="naive_vcd",
            conditions=ctx.cfg.naive.vcd_conditions,
            factory=_build_m5_intervention,
        )
