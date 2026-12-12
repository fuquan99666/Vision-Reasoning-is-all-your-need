"""SAVP-CoT report plugin extending ``diag`` analysis with latency ratio & SAVP telemetry."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..config import SummaryConfig
from ..core.registry import register_analysis
from ..diagnostics.analysis import (
    HUB_SAFE_LIMIT_BYTES,
    _pick_baseline,
    load_diag_records,
)
from ..diagnostics.analysis import run as run_diag_analysis
from ..paths import RESULTS_DIR
from .config import STATIC_CONDITIONS
from .phase1_analysis import analyze_phase1, render_phase1


def compute_savp_breakdown(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cond_order: list[str] = []
    for rec in records:
        c = str(rec.get("condition", "unknown"))
        if c not in by_cond:
            cond_order.append(c)
        by_cond[c].append(rec)

    base_cond = _pick_baseline(cond_order)
    base_lat = (
        float(np.mean([float(r.get("elapsed_s", 0.0)) for r in by_cond[base_cond]]))
        if base_cond and by_cond.get(base_cond)
        else 0.0
    )

    out: dict[str, dict[str, Any]] = {}
    for cond in cond_order:
        recs = by_cond[cond]
        n = len(recs)
        if n == 0:
            continue
        acc = float(np.mean([float(r.get("score", 0.0)) for r in recs])) * 100.0
        avg_lat = float(np.mean([float(r.get("elapsed_s", 0.0)) for r in recs]))
        lat_ratio = (avg_lat / base_lat) if base_lat > 1e-6 else 1.0
        avg_tok = float(np.mean([int(r.get("generated_tokens", 0)) for r in recs]))
        trunc_pct = float(np.mean([bool(r.get("truncated", False)) for r in recs])) * 100.0
        unparsed_pct = float(np.mean([r.get("pred") is None for r in recs])) * 100.0

        early_stop_pct = float(np.mean([bool(r.get("early_stopped", False)) for r in recs])) * 100.0
        avg_triggers = float(np.mean([int(r.get("triggers_fired", 0)) for r in recs]))
        avg_static = float(np.mean([int(r.get("static_crops_mounted", 0)) for r in recs]))
        avg_dyn = float(np.mean([int(r.get("dynamic_crops_mounted", 0)) for r in recs]))
        avg_resets = float(np.mean([int(r.get("context_resets", 0)) for r in recs]))
        avg_pruned = float(np.mean([int(r.get("context_tokens_pruned", 0)) for r in recs]))
        avg_sink_pct = float(np.mean([float(r.get("sink_dropped_frac", 0.0)) for r in recs])) * 100.0
        avg_reanchors = float(np.mean([int(r.get("mrope_reanchors", 0)) for r in recs]))
        avg_apcd_steps = float(np.mean([int(r.get("apcd_applied_steps", 0)) for r in recs]))
        avg_apcd_flips = float(np.mean([int(r.get("apcd_flip_argmax_steps", 0)) for r in recs]))

        out[cond] = {
            "n": n,
            "acc_pct": round(acc, 2),
            "avg_elapsed_s": round(avg_lat, 3),
            "latency_ratio": round(lat_ratio, 3),
            "within_120_redline": bool(lat_ratio <= 1.20),
            "avg_tokens": round(avg_tok, 1),
            "trunc_pct": round(trunc_pct, 2),
            "unparsed_pct": round(unparsed_pct, 2),
            "early_stop_pct": round(early_stop_pct, 2),
            "avg_triggers": round(avg_triggers, 2),
            "avg_static_crops": round(avg_static, 2),
            "avg_dynamic_crops": round(avg_dyn, 2),
            "avg_resets": round(avg_resets, 2),
            "avg_pruned_tokens": round(avg_pruned, 1),
            "avg_sink_filtered_pct": round(avg_sink_pct, 2),
            "avg_mrope_reanchors": round(avg_reanchors, 2),
            "avg_apcd_applied_steps": round(avg_apcd_steps, 2),
            "avg_apcd_flips": round(avg_apcd_flips, 2),
        }
    return out, cond_order


def render_savp_markdown(breakdown: dict[str, dict[str, Any]], cond_order: list[str]) -> str:
    lines = [
        "# SAVP-CoT Mechanism & Latency Breakdown",
        "",
        "| Condition | n | Acc (%) | Latency (s) | Lat Ratio | <=1.2x? | Avg Tok | Trunc (%) | Early-Stop (%) | Triggers | Static/Dyn Crops | Resets (Pruned) | Sink (%) | Reanchors | APCD (Flips) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in cond_order:
        m = breakdown.get(cond)
        if not m:
            continue
        redline = "PASS" if m["within_120_redline"] else "OVER"
        crops_str = f"{m['avg_static_crops']:.2f} / {m['avg_dynamic_crops']:.2f}"
        rst_str = f"{m['avg_resets']:.2f} ({m['avg_pruned_tokens']:.1f})"
        apcd_str = f"{m['avg_apcd_applied_steps']:.1f} ({m['avg_apcd_flips']:.2f})"
        lines.append(
            f"| `{cond}` | {m['n']} | {m['acc_pct']:.2f} | {m['avg_elapsed_s']:.2f} | "
            f"{m['latency_ratio']:.2f}x | {redline} | {m['avg_tokens']:.1f} | {m['trunc_pct']:.1f} | "
            f"{m['early_stop_pct']:.1f} | {m['avg_triggers']:.2f} | {crops_str} | {rst_str} | "
            f"{m['avg_sink_filtered_pct']:.1f} | {m['avg_mrope_reanchors']:.2f} | {apcd_str} |"
        )
    return "\n".join(lines)


@register_analysis("savp")
def run(cfg: SummaryConfig | None = None) -> dict[str, Any]:
    cfg = cfg or SummaryConfig()
    root = Path(cfg.root) if cfg.root else RESULTS_DIR / "savp"
    cfg = SummaryConfig(
        root=str(root),
        models=cfg.models,
        paper=cfg.paper,
        plots=cfg.plots,
        max_cases=cfg.max_cases,
        max_spatial_plots=cfg.max_spatial_plots,
    )
    records = load_diag_records(root)
    paired = STATIC_CONDITIONS.issubset(r["condition"] for r in records)
    phase1 = analyze_phase1(records) if paired else None
    summary = run_diag_analysis(cfg)
    breakdown, cond_order = compute_savp_breakdown(records)

    report_dir = Path(summary["report_dir"])
    savp_md = render_savp_markdown(breakdown, cond_order)
    savp_md_path = report_dir / "savp_metrics_table.md"
    savp_md_path.write_text(savp_md + "\n", encoding="utf-8")

    summary["savp_breakdown"] = breakdown
    if phase1:
        summary["phase1"] = phase1
        (report_dir / "phase1_comparison.md").write_text(render_phase1(phase1), encoding="utf-8")
    summary_json_path = report_dir / "summary.json"
    summary_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    bundle_dir = report_dir / "hub_upload"
    if bundle_dir.is_dir():
        cur_bytes = sum(p.stat().st_size for p in bundle_dir.iterdir() if p.is_file())
        if cur_bytes + savp_md_path.stat().st_size <= HUB_SAFE_LIMIT_BYTES:
            dst = bundle_dir / savp_md_path.name
            shutil.copy2(savp_md_path, dst)
            shutil.copy2(summary_json_path, bundle_dir / "summary.json")
            manifest = bundle_dir / "MANIFEST.txt"
            if manifest.is_file():
                txt = manifest.read_text(encoding="utf-8")
                cmd = f"python3 expctl.py upload <exp-id> {dst} --dest results/"
                if cmd not in txt:
                    manifest.write_text(txt.rstrip() + "\n" + cmd + "\n", encoding="utf-8")

    print("\n" + savp_md)
    print(f"SAVP breakdown   : {savp_md_path}")
    return summary
