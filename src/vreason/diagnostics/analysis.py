"""Statistical summary, qualitative case curation, plotting, and Hub export for diagnostics.

Run after any ``diag_perturb`` / ``diag_repeat`` / ``diag_inject`` job:
    python -m vreason summarize diag --root results/<exp_dir> --plots

Outputs written under ``<root>/report/``:
  - ``summary.json``          — full machine-readable metrics + McNemar tests + attention stats
  - ``summary_table.md``      — clean Markdown tables ready to paste into Hub / paper notes
  - ``cases_review.md``       — curated CoT examples (hallucinated / aware / rescued / hurt)
  - ``figures/*.png``         — (when ``--plots``) accuracy, attention curves, stacked bars, overlays
  - ``hub_upload/``           — curated ``< 10 MiB`` bundle + ``MANIFEST.txt`` for ``expctl.py upload``
"""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..config import SummaryConfig
from ..core.registry import register_analysis
from ..core.stats import mcnemar
from ..paths import RESULTS_DIR
from .attention import DEPTH_BANDS

HUB_SAFE_LIMIT_BYTES = int(9.5 * 1024 * 1024)  # Stay strictly under vthub's 10 MiB limit.
_BASE_CANDIDATES = ("clean", "baseline", "repeat_1")


def load_diag_records(root: Path) -> list[dict[str, Any]]:
    """Load and deduplicate records across ``records*.jsonl`` (multi-GPU shard safe)."""
    root = Path(root)
    if root.is_file():
        files = [root]
    else:
        files = sorted(root.glob("records*.jsonl"))
        if not files:
            files = sorted(root.glob("*.jsonl"))

    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:
                    continue
                sid = str(rec.get("id", ""))
                cond = str(rec.get("condition", ""))
                key = (sid, cond)
                if key not in dedup:
                    order.append(key)
                dedup[key] = rec
    return [dedup[k] for k in order]


def _pick_baseline(cond_order: list[str]) -> str | None:
    for cand in _BASE_CANDIDATES:
        if cand in cond_order:
            return cand
    return cond_order[0] if cond_order else None


def _aggregate_attention(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mass_sums: list[float] = []
    for rec in recs:
        for step_rec in rec.get("attention_trace") or []:
            for band in DEPTH_BANDS:
                b = step_rec.get(band)
                if b and "mass_sum" in b:
                    mass_sums.append(float(b["mass_sum"]))

    for band in DEPTH_BANDS:
        vals = [
            rec["attention_summary"][band]
            for rec in recs
            if isinstance(rec.get("attention_summary"), dict) and rec["attention_summary"].get(band)
        ]
        if not vals:
            continue
        keys = (
            "system", "image_orig", "question", "template", "cot", "cot_think",
            "cot_answer", "injected_image", "injected_other", "total_image",
            "image_orig_first20pct", "image_orig_last20pct",
            "total_image_first20pct", "total_image_last20pct",
        )
        band_agg: dict[str, Any] = {
            k: float(np.mean([v[k] for v in vals if k in v])) for k in keys
            if any(k in v for v in vals)
        }
        copies = [v["image_orig_per_copy"] for v in vals if "image_orig_per_copy" in v]
        if copies:
            n_c = min(len(c) for c in copies)
            band_agg["image_orig_per_copy"] = [
                float(np.mean([c[i] for c in copies])) for i in range(n_c)
            ]
        out[band] = band_agg

    if mass_sums:
        out["sanity_mass_sum_mean"] = float(np.mean(mass_sums))
        out["sanity_mass_sum_max_err"] = float(np.max(np.abs(np.array(mass_sums) - 1.0)))
    return out


def summarize_records(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[str], str | None]:
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cond_order: list[str] = []
    for rec in records:
        cond = str(rec.get("condition", "unknown"))
        if cond not in by_cond:
            cond_order.append(cond)
        by_cond[cond].append(rec)

    base_cond = _pick_baseline(cond_order)
    base_by_id = {
        str(r["id"]): float(r.get("score", 0.0))
        for r in by_cond.get(base_cond, [])
    } if base_cond else {}

    summary_conds: dict[str, dict[str, Any]] = {}
    for cond in cond_order:
        recs = by_cond[cond]
        n = len(recs)
        acc = float(np.mean([float(r.get("score", 0.0)) for r in recs])) * 100.0 if n else 0.0
        mean_tok = float(np.mean([int(r.get("generated_tokens", 0)) for r in recs])) if n else 0.0
        mean_in = float(np.mean([int(r.get("input_tokens", 0)) for r in recs])) if n else 0.0
        trunc_rate = float(np.mean([bool(r.get("truncated", False)) for r in recs])) * 100.0 if n else 0.0
        aware_rate = float(np.mean([bool(r.get("issue_aware", False)) for r in recs])) * 100.0 if n else 0.0
        unparsed_rate = float(np.mean([r.get("pred") is None for r in recs])) * 100.0 if n else 0.0
        mean_inj = float(np.mean([int(r.get("n_injections", 0)) for r in recs])) if n else 0.0
        interval_inj = sum(
            1 for r in recs for ev in (r.get("injection_events") or [])
            if ev.get("trigger", "interval") != "think_end_fallback"
        )
        fallback_inj = sum(
            1 for r in recs for ev in (r.get("injection_events") or [])
            if ev.get("trigger") == "think_end_fallback"
        )
        fallback_rate = (
            float(np.mean([
                any(ev.get("trigger") == "think_end_fallback" for ev in (r.get("injection_events") or []))
                for r in recs
            ])) * 100.0
            if n else 0.0
        )
        mean_s = float(np.mean([float(r.get("elapsed_s", 0.0)) for r in recs])) if n else 0.0

        delta_vs_base: float | None = None
        rescued = 0
        hurt = 0
        mcnemar_p: float | None = None
        paired_n = 0
        if base_cond and cond != base_cond and base_by_id:
            pairs = [
                (base_by_id[str(r["id"])], float(r.get("score", 0.0)))
                for r in recs if str(r["id"]) in base_by_id
            ]
            paired_n = len(pairs)
            if paired_n:
                base_acc = float(np.mean([b for b, _ in pairs])) * 100.0
                cond_acc = float(np.mean([c for _, c in pairs])) * 100.0
                delta_vs_base = cond_acc - base_acc
                cond_by_id = {str(r["id"]): int(float(r.get("score", 0.0)) >= 0.5) for r in recs}
                base_bin = {k: int(v >= 0.5) for k, v in base_by_id.items()}
                rescued, hurt, raw_p = mcnemar(base_bin, cond_by_id)
                mcnemar_p = 1.0 if math.isnan(raw_p) else float(raw_p)

        # Category breakdown if present.
        by_cat: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            cat = r.get("category")
            if cat:
                by_cat[str(cat)].append(float(r.get("score", 0.0)))
        cat_acc = {k: round(float(np.mean(v)) * 100.0, 2) for k, v in sorted(by_cat.items())}

        summary_conds[cond] = {
            "n": n,
            "accuracy": round(acc, 2),
            "paired_n": paired_n,
            "delta_vs_base": round(delta_vs_base, 2) if delta_vs_base is not None else None,
            "rescued": rescued,
            "hurt": hurt,
            "mcnemar_p": round(mcnemar_p, 4) if mcnemar_p is not None else None,
            "mean_tokens": round(mean_tok, 1),
            "mean_input_tokens": round(mean_in, 1),
            "truncated_rate": round(trunc_rate, 1),
            "issue_aware_rate": round(aware_rate, 1),
            "unparsed_rate": round(unparsed_rate, 1),
            "mean_injections": round(mean_inj, 2),
            "interval_injections": interval_inj,
            "think_end_fallback_injections": fallback_inj,
            "think_end_fallback_rate": round(fallback_rate, 1),
            "mean_elapsed_s": round(mean_s, 2),
            "category_accuracy": cat_acc,
            "attention": _aggregate_attention(recs),
        }

    meta = {
        "n_records": len(records),
        "conditions": cond_order,
        "baseline_condition": base_cond,
        "methods": sorted({str(r.get("method", "")) for r in records if r.get("method")}),
        "models": sorted({str(r.get("model", "")) for r in records if r.get("model")}),
        "benchmarks": sorted({str(r.get("benchmark", "")) for r in records if r.get("benchmark")}),
        "results": summary_conds,
    }
    return meta, by_cond, cond_order, base_cond


def render_markdown_report(summary: dict[str, Any]) -> str:
    conds = summary["conditions"]
    res = summary["results"]
    base = summary["baseline_condition"]
    lines: list[str] = [
        "# Diagnostic Experiment Summary",
        "",
        f"- **Model(s)**: {', '.join(summary['models']) or 'N/A'}",
        f"- **Benchmark(s)**: {', '.join(summary['benchmarks']) or 'N/A'}",
        f"- **Method(s)**: {', '.join(summary['methods']) or 'N/A'}",
        f"- **Baseline condition**: `{base}`",
        f"- **Total records**: {summary['n_records']}",
        "",
        "## 1. Accuracy, Reasoning Length & Issue Awareness",
        "",
        "| Condition | n | Acc (%) | Δ vs Base | Rescued / Hurt | McNemar p | Mean Tok | Trunc (%) | Issue-Aware (%) | Lookbacks (int / pre-think) | Time/Sample (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in conds:
        r = res[c]
        delta_s = "—" if r["delta_vs_base"] is None else f"{r['delta_vs_base']:+.2f}"
        rh_s = "—" if r["delta_vs_base"] is None else f"{r['rescued']} / {r['hurt']}"
        p_s = "—" if r["mcnemar_p"] is None else f"{r['mcnemar_p']:.4f}"
        lb_s = (
            f"{r['mean_injections']:.2f} ({r['interval_injections']} / {r['think_end_fallback_injections']})"
            if r["mean_injections"] > 0 else "0"
        )
        lines.append(
            f"| `{c}` | {r['n']} | **{r['accuracy']:.2f}** | {delta_s} | {rh_s} | {p_s} | "
            f"{r['mean_tokens']:.1f} | {r['truncated_rate']:.1f} | {r['issue_aware_rate']:.1f} | "
            f"{lb_s} | {r['mean_elapsed_s']:.2f} |"
        )

    # Category breakdown if available.
    all_cats = sorted({cat for c in conds for cat in res[c].get("category_accuracy", {})})
    if all_cats:
        lines.extend(["", "## 2. Per-Category Accuracy (%)", ""])
        lines.append("| Condition | " + " | ".join(all_cats) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(all_cats)) + " |")
        for c in conds:
            ca = res[c].get("category_accuracy", {})
            cells = [f"{ca[k]:.1f}" if k in ca else "—" for k in all_cats]
            lines.append(f"| `{c}` | " + " | ".join(cells) + " |")

    # Multi-depth attention table.
    lines.extend(["", "## 3. Multi-Depth Region Attention Breakdown (%)", ""])
    for band in DEPTH_BANDS:
        has_band = any((res[c].get("attention") or {}).get(band) for c in conds)
        if not has_band:
            continue
        lines.extend([
            f"### {band.capitalize()} Layers",
            "",
            "| Condition | Orig Img | Inj Img | Total Img (First20% → Last20%) | System | Question | CoT | Inj Other |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c in conds:
            att = (res[c].get("attention") or {}).get(band)
            if not att:
                continue
            f20 = att.get("total_image_first20pct", 0.0) * 100.0
            l20 = att.get("total_image_last20pct", 0.0) * 100.0
            lines.append(
                f"| `{c}` | {att.get('image_orig', 0.0) * 100:.2f} | "
                f"{att.get('injected_image', 0.0) * 100:.2f} | "
                f"**{att.get('total_image', 0.0) * 100:.2f}** ({f20:.2f} → {l20:.2f}) | "
                f"{att.get('system', 0.0) * 100:.2f} | {att.get('question', 0.0) * 100:.2f} | "
                f"{att.get('cot', 0.0) * 100:.2f} | {att.get('injected_other', 0.0) * 100:.2f} |"
            )
        lines.append("")

    # Sanity check line.
    errs = [
        (res[c].get("attention") or {}).get("sanity_mass_sum_max_err")
        for c in conds
    ]
    errs = [e for e in errs if e is not None]
    if errs:
        max_err = max(errs)
        status = "PASS" if max_err < 0.02 else "WARN"
        lines.append(f"> Attention partition normalization check: **{status}** (max |sum - 1.0| = `{max_err:.5f}`).")
        lines.append("")

    return "\n".join(lines)


def _clip(text: str, limit: int = 900) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit // 2].rstrip() + "\n... [truncated] ...\n" + text[-(limit // 2) :].lstrip()


def render_cases_review(
    by_cond: dict[str, list[dict[str, Any]]],
    cond_order: list[str],
    base_cond: str | None,
    max_cases: int = 8,
) -> str:
    """Curate representative qualitative CoT examples for human inspection."""
    lines = ["# Qualitative Case Review", ""]
    base_map = {str(r["id"]): r for r in by_cond.get(base_cond, [])} if base_cond else {}

    sections: list[tuple[str, list[dict[str, Any]]]] = []
    # 1. Blind/noisy hallucinations vs issue-aware samples (Exp 2/3)
    blind_halluc: list[dict[str, Any]] = []
    blind_aware: list[dict[str, Any]] = []
    for cond in ("no_image", "gaussian_noise"):
        for r in by_cond.get(cond, []):
            if r.get("issue_aware"):
                blind_aware.append(r)
            else:
                blind_halluc.append(r)
    if blind_halluc:
        sections.append(("No-Image / Noise: Model Did NOT Notice Issue (Hallucinated CoT)", blind_halluc[:max_cases]))
    if blind_aware:
        sections.append(("No-Image / Noise: Model Explicitly Noticed Issue", blind_aware[:max_cases]))

    # 2. Rescued vs hurt cases relative to baseline (Exp 3/4/5-8)
    rescued: list[dict[str, Any]] = []
    hurt: list[dict[str, Any]] = []
    for cond in cond_order:
        if cond == base_cond:
            continue
        for r in by_cond.get(cond, []):
            b = base_map.get(str(r["id"]))
            if not b:
                continue
            bs, cs = float(b.get("score", 0.0)), float(r.get("score", 0.0))
            if bs < 0.5 and cs >= 0.5:
                rescued.append(r)
            elif bs >= 0.5 and cs < 0.5:
                hurt.append(r)
    if rescued:
        sections.append((f"Rescued vs `{base_cond}` (Base ✗ → Cond ✓)", rescued[:max_cases]))
    if hurt:
        sections.append((f"Degraded vs `{base_cond}` (Base ✓ → Cond ✗)", hurt[:max_cases]))

    if not sections:
        sample_recs = [r for c in cond_order for r in by_cond.get(c, [])[:2]][:max_cases]
        sections.append(("Sample Outputs", sample_recs))

    for title, items in sections:
        lines.extend([f"## {title}", ""])
        for r in items:
            lines.append(
                f"### `{r.get('id')}` — `{r.get('condition')}` "
                f"(score={r.get('score')}, pred=`{r.get('pred')}`, gold=`{r.get('gold')}`, "
                f"aware={r.get('issue_aware')}, tok={r.get('generated_tokens')})"
            )
            if r.get("issue_evidence"):
                lines.append(f"- Awareness evidence: `{r['issue_evidence']}`")
            lines.append(f"- Question: {_clip(str(r.get('question', '')), 260)}")
            body = r.get("annotated_output") or r.get("output") or ""
            lines.append("```text")
            lines.append(_clip(str(body), 1000))
            lines.append("```")
            lines.append("")
    return "\n".join(lines)


def build_hub_upload_bundle(report_dir: Path, figures: list[Path]) -> dict[str, Any]:
    """Assemble a ``< 10 MiB`` directory ready for ``expctl.py upload``."""
    bundle_dir = report_dir / "hub_upload"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = [
        report_dir / "summary.json",
        report_dir / "summary_table.md",
        report_dir / "cases_review.md",
    ]
    # Priority order: overview figures first, then up to 4 spatial overlay PNGs.
    overview_figs = [p for p in figures if p.parent.name == "figures"]
    spatial_figs = [p for p in figures if p.parent.name == "spatial_overlays"][:4]
    candidates.extend(overview_figs)
    candidates.extend(spatial_figs)

    included: list[dict[str, Any]] = []
    skipped: list[str] = []
    total_bytes = 0
    for src in candidates:
        if not src.is_file():
            continue
        sz = src.stat().st_size
        if total_bytes + sz > HUB_SAFE_LIMIT_BYTES:
            skipped.append(src.name)
            continue
        dst = bundle_dir / src.name
        shutil.copy2(src, dst)
        total_bytes += sz
        included.append({"file": dst.name, "bytes": sz})

    manifest_lines = [
        "# vthub Upload Manifest (< 10 MiB bundle)",
        f"Total size: {total_bytes / 1024:.1f} KiB ({len(included)} files)",
        "",
        "Upload commands (replace <exp-id> with your claimed Hub experiment ID):",
    ]
    for item in included:
        manifest_lines.append(
            f"python3 expctl.py upload <exp-id> {bundle_dir / item['file']} --dest results/"
        )
    if skipped:
        manifest_lines.append("")
        manifest_lines.append(f"Skipped due to 10 MiB cap (keep in shared-data/): {', '.join(skipped)}")
    (bundle_dir / "MANIFEST.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    return {
        "bundle_dir": str(bundle_dir),
        "total_bytes": total_bytes,
        "files": included,
        "skipped": skipped,
    }


@register_analysis("diag")
def run(cfg: SummaryConfig | None = None) -> dict[str, Any]:
    cfg = cfg or SummaryConfig()
    root = Path(cfg.root) if cfg.root else RESULTS_DIR / "diag"
    if not root.exists():
        raise FileNotFoundError(f"diagnostic results directory not found: {root}")

    records = load_diag_records(root)
    if not records:
        raise ValueError(f"no JSONL records found under {root}")

    summary, by_cond, cond_order, base_cond = summarize_records(records)
    report_dir = (root.parent if root.is_file() else root) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    md_table = render_markdown_report(summary)
    cases_md = render_cases_review(by_cond, cond_order, base_cond, max_cases=cfg.max_cases)

    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / "summary_table.md").write_text(md_table + "\n", encoding="utf-8")
    (report_dir / "cases_review.md").write_text(cases_md + "\n", encoding="utf-8")

    figures: list[Path] = []
    if cfg.plots:
        try:
            from .viz import generate_all_plots

            figures = generate_all_plots(
                root.parent if root.is_file() else root,
                by_cond,
                summary["results"],
                cond_order,
                base_cond,
                max_spatial_plots=cfg.max_spatial_plots,
            )
        except ImportError as exc:
            print(f"[warn] matplotlib not installed; skipped PNG plots ({exc}). "
                  "Install with: pip install matplotlib")

    hub_info = build_hub_upload_bundle(report_dir, figures)
    summary["report_dir"] = str(report_dir)
    summary["figures"] = [str(p) for p in figures]
    summary["hub_upload"] = hub_info

    print(md_table)
    print(f"Report directory : {report_dir}")
    print(f"Summary table    : {report_dir / 'summary_table.md'}")
    print(f"Case review      : {report_dir / 'cases_review.md'}")
    if figures:
        print(f"Figures ({len(figures):2d})     : {report_dir / 'figures'}")
    print(
        f"Hub upload pack  : {report_dir / 'hub_upload'} "
        f"({hub_info['total_bytes'] / 1024:.1f} KiB, see MANIFEST.txt)"
    )
    return summary
