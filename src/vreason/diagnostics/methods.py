"""Registered vreason experiment methods for Qwen3-VL-8B-Thinking diagnostics.

Three methods correspond directly to the three parallelizable Hub task packs:
  - ``diag_perturb`` : Exp 2 & 3 (clean, no_image, gaussian_noise, random/saliency occlusion)
  - ``diag_repeat``  : Exp 4 (repeat input image 1/2/3/5x)
  - ``diag_inject``  : Exp 5, 6, 7, 8 (periodic text / vision / vision+text / random controls)

All three automatically run Exp 9 (shallow/mid/deep region + 2D spatial attention
tracing) and support ``--resume``, multi-GPU ``--shard-index/--shard-count``,
and ``--set runtime.smoke=true``.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..core.method import BaseMethod, RunContext
from ..core.registry import register_method
from .datasets import DiagSample, load_diagnostic_dataset, score_diag_sample
from .engine import DiagRunResult, Qwen3VLDiagnosticEngine
from .perturb import (
    compute_edge_saliency_map,
    get_saliency_provider,
    make_gaussian_noise_image,
    mask_image_by_grid,
    parse_perturb_condition,
)

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(value: str) -> str:
    return _SAFE_RE.sub("_", str(value)).strip("_") or "item"


def _resolve_output_paths(ctx: RunContext) -> tuple[Path, Path]:
    """Return ``(out_dir, records_jsonl_path)``, collision-free across shards."""
    out = ctx.output
    if out.suffix.lower() == ".jsonl":
        out_dir = out.parent
        base_stem = out.stem
    else:
        out_dir = out
        base_stem = "records"

    out_dir.mkdir(parents=True, exist_ok=True)
    if ctx.shard_count > 1:
        records_path = out_dir / f"{base_stem}_shard{ctx.shard_index}of{ctx.shard_count}.jsonl"
    else:
        records_path = out_dir / f"{base_stem}.jsonl"
    return out_dir, records_path


def _git_short_rev() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=False, timeout=3,
        )
        return res.stdout.strip() or None
    except OSError:
        return None


def _write_run_meta(out_dir: Path, ctx: RunContext, total_samples: int, shard_samples: int) -> None:
    meta_path = out_dir / (
        f"run_meta_shard{ctx.shard_index}of{ctx.shard_count}.json"
        if ctx.shard_count > 1 else "run_meta.json"
    )
    cfg_dict: dict[str, Any] = {
        "dataset": dataclasses.asdict(ctx.cfg.dataset),
        "model": dataclasses.asdict(ctx.cfg.model),
        "runtime": dataclasses.asdict(ctx.cfg.runtime),
        "generation": dataclasses.asdict(ctx.cfg.generation),
        "diag": dataclasses.asdict(ctx.cfg.diag),
    }
    payload = {
        "method": ctx.method,
        "model_name": ctx.model_name,
        "model_path": str(ctx.model_path),
        "git_rev": _git_short_rev(),
        "started_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_samples": total_samples,
        "shard_samples": shard_samples,
        "shard_index": ctx.shard_index,
        "shard_count": ctx.shard_count,
        "config": cfg_dict,
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _save_preview_png(img: Image.Image, path: Path, max_side: int = 1024) -> str:
    """Save a compact RGB preview PNG so offline visualization needs no raw dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
    rgb.save(path, format="PNG", optimize=True)
    return path.name


def _save_spatial_npz(
    out_dir: Path,
    sample: DiagSample,
    condition: str,
    res: DiagRunResult,
    *,
    mask_grid: np.ndarray | None = None,
    saliency_grid: np.ndarray | None = None,
) -> str | None:
    if not res.spatial_snapshots and mask_grid is None and saliency_grid is None:
        return None
    sdir = out_dir / "spatial_maps"
    sdir.mkdir(parents=True, exist_ok=True)
    fname = f"{_safe_name(sample.id)}__{_safe_name(condition)}.npz"
    arrays: dict[str, Any] = {
        "image_size": np.array(sample.image.size, dtype=np.int32),  # (W, H)
    }
    if res.spatial_snapshots:
        arrays["maps"] = np.stack([s["maps"] for s in res.spatial_snapshots], axis=0)  # (S, 3, H, W)
        arrays["steps"] = np.array([s["step"] for s in res.spatial_snapshots], dtype=np.int32)
        arrays["phases"] = np.array([s["phase"] for s in res.spatial_snapshots])
    if mask_grid is not None:
        arrays["mask_grid"] = np.asarray(mask_grid, dtype=bool)
    if saliency_grid is not None:
        arrays["saliency_grid"] = np.asarray(saliency_grid, dtype=np.float32)
    np.savez_compressed(sdir / fname, **arrays)
    return f"spatial_maps/{fname}"


def _build_record(
    *,
    sample: DiagSample,
    condition: str,
    model_name: str,
    method: str,
    res: DiagRunResult,
    cfg,
    elapsed_s: float,
    spatial_file: str | None = None,
    preview_file: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scored = score_diag_sample(
        sample,
        res.output_text,
        think_end=cfg.model.think_end,
        hit_max_tokens=res.hit_max_tokens,
    )
    rec: dict[str, Any] = {
        "id": sample.id,
        "benchmark": sample.benchmark,
        "category": sample.category,
        "kind": sample.kind,
        "gold": sample.gold,
        "condition": condition,
        "method": method,
        "model": model_name,
        "image_size": list(sample.image.size),
        "question": sample.question,
        "output": res.output_text,
        "annotated_output": res.annotated_text,
        **scored.to_dict(),
        "think_chars": len(scored.think_text),
        "answer_chars": len(scored.answer_text),
        "input_tokens": res.input_tokens,
        "generated_tokens": res.generated_tokens,
        "hit_max_tokens": res.hit_max_tokens,
        "think_end_step": res.think_end_step,
        "n_image_runs": res.n_image_runs,
        "grid_hw": list(res.grid_hw) if res.grid_hw else None,
        "n_injections": len(res.injection_events),
        "injection_events": res.injection_events,
        "attention_summary": res.attention_summary,
        "attention_trace": res.attention_trace,
        "spatial_file": spatial_file,
        "preview_file": preview_file,
        "elapsed_s": round(elapsed_s, 3),
    }
    if extra:
        rec.update(extra)
    return rec


def _load_engine(ctx: RunContext) -> Qwen3VLDiagnosticEngine:
    from ..core.backends import hf

    ctx.set_gpu()
    proc = hf.load_processor(ctx.model_path)
    model = hf.load_model(ctx.model_path, gpu=0)
    return Qwen3VLDiagnosticEngine(model, proc, ctx.spec, device=hf.device_name(0))


def _prepare_samples(ctx: RunContext) -> tuple[list[DiagSample], int]:
    all_samples = load_diagnostic_dataset(ctx.cfg)
    total = len(all_samples)
    if ctx.cfg.runtime.smoke:
        all_samples = all_samples[:2]
    sharded = ctx.shard(all_samples)
    return sharded, total


def _effective_cap(ctx: RunContext) -> int:
    return 64 if ctx.cfg.runtime.smoke else int(ctx.cfg.generation.max_new_tokens)


# --------------------------------------------------------------------------- Method 1: diag_perturb (Exp 2 & 3)

@register_method("diag_perturb")
class DiagPerturbMethod(BaseMethod):
    """Exp 2 & 3: clean / no-image / Gaussian noise / random & saliency occlusion."""

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        diag = cfg.diag
        parsed_conds = [(c, parse_perturb_condition(c)) for c in diag.perturb_conditions]
        need_saliency = any(
            spec["kind"] == "mask" and spec["mode"] != "random"
            for _, spec in parsed_conds
        )
        samples, total = _prepare_samples(ctx)
        out_dir, records_path = _resolve_output_paths(ctx)
        _write_run_meta(out_dir, ctx, total_samples=total, shard_samples=len(samples))

        done = (
            ctx.done_keys(path=records_path, fields=("id", "condition"), glob="records*.jsonl")
            if cfg.runtime.resume else {}
        )
        cap = _effective_cap(ctx)
        ctx.logger.info(
            "diag_perturb model=%s benchmark=%s n=%d/%d conds=%s cap=%d",
            ctx.model_name, diag.benchmark, len(samples), total,
            list(diag.perturb_conditions), cap,
        )

        engine = _load_engine(ctx)
        mode_flag = "a" if cfg.runtime.resume else "w"
        with open(records_path, mode_flag, encoding="utf-8") as fh:
            for s_idx, sample in enumerate(samples):
                save_visual = s_idx < diag.save_visual_samples
                orig_preview: str | None = None
                if save_visual:
                    orig_preview = _save_preview_png(
                        sample.image, out_dir / "samples" / f"{_safe_name(sample.id)}__orig.png"
                    )

                # Compute saliency grid once per sample if any saliency condition is pending.
                saliency_grid: np.ndarray | None = None
                saliency_hw = (diag.mask_grid_size, diag.mask_grid_size)
                pending_for_sample = [c for c, _ in parsed_conds if (sample.id, c) not in done]
                if not pending_for_sample:
                    continue

                if need_saliency or any(spec["kind"] == "mask" for _, spec in parsed_conds):
                    if diag.saliency_method == "self_attn":
                        try:
                            saliency_grid, saliency_hw = engine.compute_self_attn_saliency(
                                sample.image, sample.question, cfg
                            )
                        except Exception as exc:  # noqa: BLE001
                            ctx.logger.warning(
                                "[saliency fallback->edge] %s: %s", sample.id, exc
                            )
                            saliency_grid = compute_edge_saliency_map(
                                sample.image, diag.mask_grid_size, diag.mask_grid_size
                            )
                            saliency_hw = saliency_grid.shape
                    else:
                        prov = get_saliency_provider(diag.saliency_method)
                        if prov is not None:
                            saliency_grid = prov(
                                sample.image, sample.question, diag.mask_grid_size, diag.mask_grid_size
                            )
                        else:
                            saliency_grid = compute_edge_saliency_map(
                                sample.image, diag.mask_grid_size, diag.mask_grid_size
                            )
                        saliency_hw = saliency_grid.shape

                for cond_name, spec in parsed_conds:
                    if (sample.id, cond_name) in done:
                        continue
                    t0 = time.perf_counter()
                    mask_grid: np.ndarray | None = None
                    cond_preview: str | None = orig_preview
                    extra: dict[str, Any] = {"perturb_spec": spec}

                    try:
                        if spec["kind"] == "clean":
                            imgs = [sample.image]
                        elif spec["kind"] == "no_image":
                            imgs = None
                        elif spec["kind"] == "gaussian_noise":
                            noisy = make_gaussian_noise_image(
                                sample.image,
                                seed=diag.noise_seed + s_idx,
                                mode=diag.noise_mode,
                            )
                            imgs = [noisy]
                            if save_visual:
                                cond_preview = _save_preview_png(
                                    noisy,
                                    out_dir / "samples" / f"{_safe_name(sample.id)}__{cond_name}.png",
                                )
                        else:
                            occ_img, mask_grid = mask_image_by_grid(
                                sample.image,
                                saliency_grid=saliency_grid,
                                ratio=spec["ratio"],
                                mode=spec["mode"],
                                fill=diag.mask_fill,
                                seed=diag.noise_seed + s_idx,
                                fallback_grid=saliency_hw,
                            )
                            imgs = [occ_img]
                            extra["actual_mask_ratio"] = float(mask_grid.mean())
                            extra["saliency_method"] = diag.saliency_method
                            if save_visual:
                                cond_preview = _save_preview_png(
                                    occ_img,
                                    out_dir / "samples" / f"{_safe_name(sample.id)}__{cond_name}.png",
                                )

                        res = engine.generate(
                            question=sample.question,
                            images=imgs,
                            cfg=cfg,
                            inject_mode="baseline",
                            max_new_tokens=cap,
                        )
                    except Exception as exc:  # noqa: BLE001
                        ctx.logger.warning("[error] %s %s: %s", sample.id, cond_name, exc)
                        continue

                    elapsed = time.perf_counter() - t0
                    spatial_file = _save_spatial_npz(
                        out_dir, sample, cond_name, res,
                        mask_grid=mask_grid,
                        saliency_grid=saliency_grid if spec["kind"] == "mask" else None,
                    )
                    rec = _build_record(
                        sample=sample, condition=cond_name, model_name=ctx.model_name,
                        method="diag_perturb", res=res, cfg=cfg, elapsed_s=elapsed,
                        spatial_file=spatial_file, preview_file=cond_preview, extra=extra,
                    )
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    ctx.logger.info(
                        "%s %s score=%.0f aware=%s tok=%d trunc=%s %.1fs",
                        sample.id, cond_name, rec["score"], rec["issue_aware"],
                        rec["generated_tokens"], rec["truncated"], elapsed,
                    )
        ctx.logger.info("DONE -> %s", records_path)


# --------------------------------------------------------------------------- Method 2: diag_repeat (Exp 4)

@register_method("diag_repeat")
class DiagRepeatMethod(BaseMethod):
    """Exp 4: Repeat the input image K times (default 1/2/3/5) as visual input."""

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        diag = cfg.diag
        samples, total = _prepare_samples(ctx)
        out_dir, records_path = _resolve_output_paths(ctx)
        _write_run_meta(out_dir, ctx, total_samples=total, shard_samples=len(samples))

        done = (
            ctx.done_keys(path=records_path, fields=("id", "condition"), glob="records*.jsonl")
            if cfg.runtime.resume else {}
        )
        cap = _effective_cap(ctx)
        ctx.logger.info(
            "diag_repeat model=%s benchmark=%s n=%d/%d counts=%s cap=%d",
            ctx.model_name, diag.benchmark, len(samples), total,
            list(diag.repeat_counts), cap,
        )

        engine = _load_engine(ctx)
        mode_flag = "a" if cfg.runtime.resume else "w"
        with open(records_path, mode_flag, encoding="utf-8") as fh:
            for s_idx, sample in enumerate(samples):
                preview_file: str | None = None
                if s_idx < diag.save_visual_samples:
                    preview_file = _save_preview_png(
                        sample.image, out_dir / "samples" / f"{_safe_name(sample.id)}__orig.png"
                    )
                for k in diag.repeat_counts:
                    cond_name = f"repeat_{k}"
                    if (sample.id, cond_name) in done:
                        continue
                    t0 = time.perf_counter()
                    try:
                        res = engine.generate(
                            question=sample.question,
                            images=[sample.image] * k,
                            cfg=cfg,
                            inject_mode="baseline",
                            max_new_tokens=cap,
                        )
                    except Exception as exc:  # noqa: BLE001
                        ctx.logger.warning("[error] %s %s: %s", sample.id, cond_name, exc)
                        continue
                    elapsed = time.perf_counter() - t0
                    spatial_file = _save_spatial_npz(out_dir, sample, cond_name, res)
                    rec = _build_record(
                        sample=sample, condition=cond_name, model_name=ctx.model_name,
                        method="diag_repeat", res=res, cfg=cfg, elapsed_s=elapsed,
                        spatial_file=spatial_file, preview_file=preview_file,
                        extra={"repeat_count": k},
                    )
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    ctx.logger.info(
                        "%s %s score=%.0f tok=%d in_tok=%d %.1fs",
                        sample.id, cond_name, rec["score"], rec["generated_tokens"],
                        rec["input_tokens"], elapsed,
                    )
        ctx.logger.info("DONE -> %s", records_path)


# --------------------------------------------------------------------------- Method 3: diag_inject (Exp 5, 6, 7, 8)

@register_method("diag_inject")
class DiagInjectMethod(BaseMethod):
    """Exp 5-8: Periodic mid-CoT injection (text / vision / vision+text / random controls)."""

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        diag = cfg.diag
        # In smoke mode, shorten inject_interval so injection codepaths actually execute.
        if cfg.runtime.smoke and diag.inject_interval > 16:
            smoke_diag = dataclasses.replace(diag, inject_interval=16, max_injections=2, attn_every=8)
            sections = dict(cfg.sections)
            sections["diag"] = smoke_diag
            cfg = dataclasses.replace(cfg, sections=sections)
            diag = smoke_diag

        samples, total = _prepare_samples(ctx)
        out_dir, records_path = _resolve_output_paths(ctx)
        _write_run_meta(out_dir, ctx, total_samples=total, shard_samples=len(samples))

        done = (
            ctx.done_keys(path=records_path, fields=("id", "condition"), glob="records*.jsonl")
            if cfg.runtime.resume else {}
        )
        cap = _effective_cap(ctx)
        ctx.logger.info(
            "diag_inject model=%s benchmark=%s n=%d/%d conds=%s interval=%d max_inj=%d cap=%d",
            ctx.model_name, diag.benchmark, len(samples), total,
            list(diag.inject_conditions), diag.inject_interval, diag.max_injections, cap,
        )

        engine = _load_engine(ctx)
        mode_flag = "a" if cfg.runtime.resume else "w"
        with open(records_path, mode_flag, encoding="utf-8") as fh:
            for s_idx, sample in enumerate(samples):
                preview_file: str | None = None
                if s_idx < diag.save_visual_samples:
                    preview_file = _save_preview_png(
                        sample.image, out_dir / "samples" / f"{_safe_name(sample.id)}__orig.png"
                    )
                for cond_name in diag.inject_conditions:
                    if (sample.id, cond_name) in done:
                        continue
                    t0 = time.perf_counter()
                    try:
                        res = engine.generate(
                            question=sample.question,
                            images=[sample.image],
                            cfg=cfg,
                            inject_mode=cond_name,
                            max_new_tokens=cap,
                        )
                    except Exception as exc:  # noqa: BLE001
                        ctx.logger.warning("[error] %s %s: %s", sample.id, cond_name, exc)
                        continue
                    elapsed = time.perf_counter() - t0
                    spatial_file = _save_spatial_npz(out_dir, sample, cond_name, res)
                    rec = _build_record(
                        sample=sample, condition=cond_name, model_name=ctx.model_name,
                        method="diag_inject", res=res, cfg=cfg, elapsed_s=elapsed,
                        spatial_file=spatial_file, preview_file=preview_file,
                        extra={
                            "inject_interval": diag.inject_interval,
                            "max_injections": diag.max_injections,
                            "inject_on_think_end_if_none": diag.inject_on_think_end_if_none,
                            "vision_text_order": diag.vision_text_order,
                        },
                    )
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    ctx.logger.info(
                        "%s %s score=%.0f inj=%d tok=%d %.1fs",
                        sample.id, cond_name, rec["score"], rec["n_injections"],
                        rec["generated_tokens"], elapsed,
                    )
        ctx.logger.info("DONE -> %s", records_path)
