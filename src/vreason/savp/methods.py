"""Registered CLI methods ``savp_cot`` and ``savp_calib`` for SAVP-CoT."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

from ..core.method import BaseMethod, RunContext
from ..core.registry import register_method
from ..diagnostics.integrity import prepare_run, verify_shard
from ..diagnostics.datasets import DiagSample, load_diagnostic_dataset, materialize_samples
from ..diagnostics.methods import (
    _build_record,
    _effective_cap,
    _resolve_output_paths,
    _safe_name,
    _save_preview_png,
    _save_spatial_npz,
)
from .calibration import apply_calibration_overrides, calibrate_from_records
from .engine import Qwen3VLSavpEngine
from .config import PLANNED_CONDITIONS
from .phase1 import Phase1
from .saliency import SaliencyExpert, run_saliency_sanity_check


def _prepare_savp_samples(ctx: RunContext) -> tuple[list[DiagSample], int]:
    """Load dataset with optional ``savp.sample_offset`` before sharding (disjoint H1 splits)."""
    cfg = ctx.cfg
    offset = int(cfg.savp.sample_offset)
    if offset > 0:
        # Temporarily bypass max_samples to slice [offset : offset + max_samples) cleanly.
        ds_full = dataclasses.replace(cfg.dataset, max_samples=None)
        cfg_full = dataclasses.replace(cfg, dataset=ds_full)
        all_samples = load_diagnostic_dataset(cfg_full, defer_images=True)
        end = offset + int(cfg.dataset.max_samples) if cfg.dataset.max_samples is not None else None
        all_samples = all_samples[offset:end]
    else:
        all_samples = load_diagnostic_dataset(cfg, defer_images=True)

    total = len(all_samples)
    if cfg.runtime.smoke:
        all_samples = all_samples[:2]
    sharded = ctx.shard(all_samples)
    return sharded, total


def _smoke_savp_cfg(cfg: Any) -> Any:
    """Shorten warmup/trigger/stop windows in 64-token smoke mode so all paths execute."""
    savp_smoke = dataclasses.replace(
        cfg.savp,
        warmup_tokens=min(cfg.savp.warmup_tokens, 6),
        stop_window=min(cfg.savp.stop_window, 8),
        min_think_tokens=min(cfg.savp.min_think_tokens, 12),
        min_trigger_gap=min(cfg.savp.min_trigger_gap, 8),
        periodic_interval=min(cfg.savp.periodic_interval, 16),
    )
    diag_smoke = dataclasses.replace(cfg.diag, attn_every=8)
    sections = dict(cfg.sections)
    sections["savp"] = savp_smoke
    sections["diag"] = diag_smoke
    return dataclasses.replace(cfg, sections=sections)


def _load_savp_engine(ctx: RunContext) -> Qwen3VLSavpEngine:
    from ..core.backends import hf

    ctx.set_gpu()
    proc = hf.load_processor(ctx.model_path)
    model = hf.load_model(ctx.model_path, gpu=0)
    return Qwen3VLSavpEngine(model, proc, ctx.spec, device=hf.device_name(0))


def _save_crop_previews(out_dir: Path, sample: DiagSample, cond_name: str, crop_images: list[tuple[int, Any]]) -> None:
    if not crop_images:
        return
    cdir = out_dir / "pool_crops"
    cdir.mkdir(parents=True, exist_ok=True)
    for slot_id, img in crop_images:
        fname = f"{_safe_name(sample.id)}__{_safe_name(cond_name)}__slot{slot_id}.png"
        img.convert("RGB").save(cdir / fname, format="PNG")


@register_method("savp_cot")
class SavpCotMethod(BaseMethod):
    """Run SAVP-CoT Stage 1-4 and H2/H3 falsification conditions on Qwen3-VL."""

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        if cfg.runtime.smoke:
            cfg = _smoke_savp_cfg(cfg)
            ctx = dataclasses.replace(ctx, cfg=cfg)

        diag = cfg.diag
        savp = apply_calibration_overrides(cfg.savp)
        cfg = dataclasses.replace(cfg, sections={**cfg.sections, "savp": savp})
        ctx = dataclasses.replace(ctx, cfg=cfg)
        samples, total = _prepare_savp_samples(ctx)
        out_dir, records_path = _resolve_output_paths(ctx)
        done, manifest = prepare_run(ctx, records_path, samples, total, savp.conditions)
        failures = []
        if cfg.runtime.resume and len(done) == len(samples) * len(manifest["conditions"]):
            ctx.logger.info("Already complete: %s", records_path)
            return
        cap = _effective_cap(ctx)
        ctx.logger.info(
            "savp_cot model=%s benchmark=%s n=%d/%d offset=%d conds=%s cap=%d",
            ctx.model_name, diag.benchmark, len(samples), total,
            savp.sample_offset, list(savp.conditions), cap,
        )

        engine = _load_savp_engine(ctx)
        saliency_expert = SaliencyExpert(savp, device=engine.device)
        phase = (Phase1(cfg, engine.processor, out_dir / "retrieval", engine.device)
                 if PLANNED_CONDITIONS.intersection(savp.conditions) else None)
        adaptive_triggers_by_id = {
            sid: rec["triggers_fired"] for (sid, cond), rec in done.items() if cond == "trig_adaptive"
        }

        mode_flag = "a" if cfg.runtime.resume else "w"
        with open(records_path, mode_flag, encoding="utf-8") as fh:
            for s_idx, sample in enumerate(materialize_samples(samples)):
                preview_file: str | None = None
                if s_idx < diag.save_visual_samples:
                    preview_file = _save_preview_png(
                        sample.image, out_dir / "samples" / f"{_safe_name(sample.id)}__orig.png"
                    )
                item = None
                conditions = savp.conditions
                if phase is not None:
                    # Rotate order so the baseline is not always the first prefill.
                    offset = s_idx % len(conditions)
                    conditions = conditions[offset:] + conditions[:offset]
                for cond_name in conditions:
                    if (sample.id, cond_name) in done:
                        continue
                    matched_budget = (
                        adaptive_triggers_by_id.get(sample.id)
                        if cond_name == "trig_random_matched" else None
                    )
                    try:
                        plan = None
                        if cond_name in PLANNED_CONDITIONS:
                            if item is None:
                                item = phase.retrieve(sample)
                            plan = phase.for_condition(item, cond_name, sample.id)
                        t0 = time.perf_counter()
                        run_res = engine.generate(
                            question=sample.question,
                            images=[sample.image],
                            cfg=cfg,
                            condition=cond_name,
                            saliency_expert=saliency_expert,
                            max_new_tokens=cap,
                            target_random_triggers=matched_budget,
                            crop_plan=plan,
                            initial_candidates=item.candidates if item is not None else (),
                        )
                    except Exception as exc:  # noqa: BLE001
                        failures.append({"id": sample.id, "condition": cond_name, "error": str(exc)})
                        ctx.logger.warning("[error] %s %s: %s", sample.id, cond_name, exc)
                        continue

                    elapsed = time.perf_counter() - t0
                    if plan is not None:
                        # Both matched conditions depend on the same proposal and gate.
                        pipeline_ms = item.detection_ms + item.planning_ms
                        run_res.extra_metrics.update(
                            retrieval_key=item.key, cache_hit=item.cache_hit,
                            evidence_type=item.spec.evidence_type, crop_plan=dataclasses.asdict(plan),
                            retrieval_ms=round(pipeline_ms, 3), generation_s=round(elapsed, 4),
                            saliency_latency_ms=round(item.detection_ms, 3),
                        )
                        elapsed += pipeline_ms / 1000
                    if cond_name in ("trig_adaptive", "stage3_full", "stage4_full"):
                        adaptive_triggers_by_id[sample.id] = int(
                            run_res.extra_metrics.get("triggers_fired", 0)
                        )

                    if savp.save_crop_previews and s_idx < diag.save_visual_samples:
                        _save_crop_previews(out_dir, sample, cond_name, run_res.crop_images)

                    spatial_file = _save_spatial_npz(out_dir, sample, cond_name, run_res.diag)
                    rec = _build_record(
                        sample=sample,
                        condition=cond_name,
                        model_name=ctx.model_name,
                        method="savp_cot",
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
                        "%s %s score=%.0f tok=%d trig=%d crops=%d rst=%d %.1fs",
                        sample.id,
                        cond_name,
                        rec["score"],
                        rec["generated_tokens"],
                        rec.get("triggers_fired", 0),
                        rec.get("total_pool_slots", 0),
                        rec.get("context_resets", 0),
                        elapsed,
                    )
        verify_shard(records_path, manifest, failures)
        ctx.logger.info("DONE -> %s", records_path)


@register_method("savp_calib")
class SavpCalibMethod(BaseMethod):
    """Stage-0 standalone saliency check & H1 Youden's J threshold calibration (no VLM load)."""

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        savp = cfg.savp
        out_dir = ctx.output if ctx.output.suffix == "" else ctx.output.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        if savp.calib_mode == "phase1_retrieval":
            from .phase1 import run_retrieval

            samples, _ = _prepare_savp_samples(ctx)
            run_retrieval(ctx, samples, out_dir)
            return

        if savp.calib_mode == "saliency_check":
            samples, total = _prepare_savp_samples(ctx)
            ctx.logger.info(
                "savp_calib mode=saliency_check benchmark=%s backend=%s n=%d/%d",
                cfg.diag.benchmark, savp.saliency_backend, len(samples), total,
            )
            ctx.set_gpu()
            report = run_saliency_sanity_check(samples, savp, out_dir)
            ctx.logger.info(
                "Saliency check DONE: hit_rate=%.1f%% mean_slots=%.2f p50=%.1fms -> %s",
                report["admit_hit_rate_pct"],
                report["mean_admitted_slots"],
                report["latency_ms_p50"],
                out_dir / "saliency_check_summary.md",
            )
            return

        if savp.calib_mode == "fit_thresholds":
            if not savp.calib_thinking_records:
                raise ValueError("savp.calib_thinking_records is required for calib_mode='fit_thresholds'")
            params = calibrate_from_records(
                thinking_records_path=savp.calib_thinking_records,
                instruct_records_path=savp.calib_instruct_records,
                output_dir=out_dir,
                base_cfg=savp,
            )
            ctx.logger.info(
                "H1 calibration DONE: overrides=%s -> %s",
                params["recommended_overrides"],
                out_dir / "calibration_params.json",
            )
            return

        raise ValueError(f"unknown savp.calib_mode: {savp.calib_mode!r}")
