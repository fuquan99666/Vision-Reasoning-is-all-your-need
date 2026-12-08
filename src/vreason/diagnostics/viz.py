"""Matplotlib visualization helpers for diagnostic experiments.

All plots render headlessly (``Agg`` backend) into ``<root>/report/figures/``:
  1. ``accuracy_and_length.png``        — accuracy, delta vs base, length & awareness
  2. ``image_attention_by_condition.png`` — shallow/mid/deep total image attention curves
  3. ``attention_region_evolution.png`` — per-region attention curves with injection markers
  4. ``attention_region_stacked_bar.png`` — 100% stacked region breakdown per condition
  5. ``repeat_copy_attention.png``      — (Exp 4 only) per-copy attention across copies 1..K
  6. ``spatial_overlays/*.png``         — 2D attention heatmaps restored onto original images
                                          (+ occlusion comparison grids for Exp 3)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .attention import DEPTH_BANDS

REGION_PLOT_ORDER: tuple[tuple[str, str, str], ...] = (
    ("image_orig", "Orig Image", "#1f77b4"),
    ("injected_image", "Injected Image", "#17becf"),
    ("system", "System Prompt", "#9467bd"),
    ("question", "Question Prompt", "#2ca02c"),
    ("cot", "Generated CoT", "#ff7f0e"),
    ("injected_other", "Injected Text/Rand", "#d62728"),
    ("template", "Template/Special", "#bcbd22"),
)


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _bin_curve(trace: list[dict[str, Any]], band: str, key: str, n_bins: int = 20) -> np.ndarray | None:
    pts: list[tuple[float, float]] = []
    steps = [r["step"] for r in trace if r.get(band) is not None]
    if not steps:
        return None
    max_step = max(max(steps), 1)
    for r in trace:
        b = r.get(band)
        if b is None or key not in b:
            continue
        prog = float(r["step"]) / float(max_step)
        pts.append((prog, float(b[key])))
    if not pts:
        return None
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, n_bins)
    return np.interp(grid, xs, ys)


def _mean_injection_positions_by_trigger(
    records: list[dict[str, Any]],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return ``(interval_marks, think_end_marks)`` where each item is ``(norm_prog, mean_step)``."""
    by_interval: dict[int, list[tuple[float, float]]] = {}
    by_fallback: list[tuple[float, float]] = []
    for rec in records:
        tot = max(int(rec.get("generated_tokens") or 1), 1)
        for ev in rec.get("injection_events") or []:
            step = float(ev.get("step", 0))
            prog = min(1.0, step / float(tot))
            trig = str(ev.get("trigger") or "interval")
            if trig == "think_end_fallback":
                by_fallback.append((prog, step))
            else:
                idx = int(ev.get("injection_idx", 0))
                by_interval.setdefault(idx, []).append((prog, step))

    interval_marks = [
        (float(np.mean([p for p, _ in by_interval[k]])), float(np.mean([s for _, s in by_interval[k]])))
        for k in sorted(by_interval)
    ]
    fallback_marks = (
        [(float(np.mean([p for p, _ in by_fallback])), float(np.mean([s for _, s in by_fallback])))]
        if by_fallback else []
    )
    return interval_marks, fallback_marks


def _draw_lookback_vlines(
    ax,
    interval_marks: list[tuple[float, float]],
    fallback_marks: list[tuple[float, float]],
    *,
    show_labels: bool = True,
    add_legend_labels: bool = False,
) -> None:
    """Draw clearly labeled vertical markers for 512t-interval and pre-</think> lookbacks."""
    ymin, ymax = ax.get_ylim()
    y_top = ymax - (ymax - ymin) * 0.04 if ymax > ymin else 1.0
    for idx, (prog, mstep) in enumerate(interval_marks):
        x_pct = prog * 100.0
        ax.axvline(
            x_pct, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.82,
            label=("Lookback (interval)" if (add_legend_labels and idx == 0) else None),
        )
        if show_labels:
            ax.text(
                x_pct + 0.8, y_top, f"LB#{idx + 1}\n(~{mstep:.0f}t)",
                color="#c0392b", fontsize=6.5, va="top", ha="left", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
            )
    for idx, (prog, mstep) in enumerate(fallback_marks):
        x_pct = prog * 100.0
        ax.axvline(
            x_pct, color="#8e44ad", linestyle="-.", linewidth=1.25, alpha=0.85,
            label=("Lookback (pre-</think>)" if (add_legend_labels and idx == 0) else None),
        )
        if show_labels:
            ax.text(
                x_pct - 0.8, y_top, f"pre-</think>\n(~{mstep:.0f}t)",
                color="#8e44ad", fontsize=6.5, va="top", ha="right", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
            )


def plot_accuracy_and_length(
    summary_conds: dict[str, dict[str, Any]],
    cond_order: list[str],
    base_cond: str | None,
    out_path: Path,
) -> Path:
    plt = _import_plt()
    has_awareness = any((summary_conds[c].get("issue_aware_rate") or 0.0) > 0.0 for c in cond_order)
    ncols = 3 if has_awareness else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6), dpi=160)
    if ncols == 1:
        axes = [axes]

    x = np.arange(len(cond_order))
    accs = [summary_conds[c]["accuracy"] for c in cond_order]
    toks = [summary_conds[c]["mean_tokens"] for c in cond_order]
    truncs = [summary_conds[c]["truncated_rate"] for c in cond_order]
    colors = ["#2b5c8f" if c == base_cond else "#4c8cb5" for c in cond_order]

    # Panel 1: Accuracy
    ax0 = axes[0]
    bars = ax0.bar(x, accs, color=colors, edgecolor="#222222", linewidth=0.6)
    if base_cond and base_cond in summary_conds:
        ax0.axhline(summary_conds[base_cond]["accuracy"], color="#d62728", linestyle="--", linewidth=1.1, alpha=0.8)
    for bar, c, val in zip(bars, cond_order, accs):
        delta = summary_conds[c].get("delta_vs_base")
        p_val = summary_conds[c].get("mcnemar_p")
        star = "*" if (p_val is not None and p_val < 0.05) else ""
        lbl = f"{val:.1f}%" if delta is None else f"{val:.1f}%\n({delta:+.1f}{star})"
        ax0.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, lbl,
                 ha="center", va="bottom", fontsize=7.5)
    ax0.set_ylim(0, min(115, max(accs + [10]) + 18))
    ax0.set_xticks(x)
    ax0.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8)
    ax0.set_ylabel("Accuracy (%)")
    ax0.set_title("Accuracy by Condition (* p<0.05)")
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 2: Mean tokens & truncation
    ax1 = axes[1]
    bars1 = ax1.bar(x, toks, color="#6aa84f", edgecolor="#222222", linewidth=0.6, alpha=0.85)
    for bar, tval, tr in zip(bars1, toks, truncs):
        lbl = f"{tval:.0f}\n({tr:.0f}% tr)" if tr > 0 else f"{tval:.0f}"
        ax1.text(bar.get_x() + bar.get_width() / 2.0, tval + max(toks + [10]) * 0.02,
                 lbl, ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylim(0, max(toks + [10]) * 1.22)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Mean Generated Tokens")
    ax1.set_title("Reasoning Length & Truncation")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 3: Image-issue awareness rate (for Exp 2/3)
    if has_awareness:
        ax2 = axes[2]
        awares = [summary_conds[c]["issue_aware_rate"] for c in cond_order]
        bars2 = ax2.bar(x, awares, color="#e69138", edgecolor="#222222", linewidth=0.6)
        for bar, aval in zip(bars2, awares):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, aval + 1.5,
                     f"{aval:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.set_ylim(0, min(115, max(awares + [10]) + 16))
        ax2.set_xticks(x)
        ax2.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8)
        ax2.set_ylabel("Issue-Aware CoT (%)")
        ax2.set_title("Model Explicitly Noticed Image Issue")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_image_attention_by_condition(
    by_cond: dict[str, list[dict[str, Any]]],
    cond_order: list[str],
    out_path: Path,
    n_bins: int = 20,
) -> Path | None:
    plt = _import_plt()
    grid = np.linspace(0.0, 100.0, n_bins)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160, sharey=False)
    any_data = False

    # Collect pooled lookback marks across intervention conditions for clear reference lines.
    all_inj_recs = [r for c in cond_order for r in by_cond.get(c, []) if r.get("injection_events")]
    int_marks, fb_marks = _mean_injection_positions_by_trigger(all_inj_recs)

    for ax_idx, (ax, band) in enumerate(zip(axes, DEPTH_BANDS)):
        for cond in cond_order:
            curves = []
            for rec in by_cond.get(cond, []):
                c = _bin_curve(rec.get("attention_trace") or [], band, "total_image", n_bins=n_bins)
                if c is not None:
                    curves.append(c)
            if not curves:
                continue
            any_data = True
            mean_c = np.mean(curves, axis=0) * 100.0
            ax.plot(grid, mean_c, marker="o", markersize=2.8, linewidth=1.6, label=cond)
        if any_data and (int_marks or fb_marks):
            _draw_lookback_vlines(
                ax, int_marks, fb_marks,
                show_labels=(ax_idx == 0),
                add_legend_labels=(ax_idx == len(DEPTH_BANDS) - 1),
            )
        ax.set_title(f"{band.capitalize()} Layers: Total Image Attention")
        ax.set_xlabel("Normalized Generation Progress (%)")
        ax.set_ylabel("Attention Mass (%)")
        ax.grid(True, linestyle=":", alpha=0.5)

    if not any_data:
        plt.close(fig)
        return None

    axes[-1].legend(loc="upper right", fontsize=7.5, framealpha=0.85)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_attention_region_evolution(
    by_cond: dict[str, list[dict[str, Any]]],
    cond_order: list[str],
    out_path: Path,
    n_bins: int = 20,
) -> Path | None:
    """Plot region-wise attention curves (shallow/mid/deep) for up to 4 representative conditions."""
    plt = _import_plt()
    # Select conditions with non-empty attention traces.
    valid_conds = [
        c for c in cond_order
        if any(rec.get("attention_trace") for rec in by_cond.get(c, []))
    ]
    if not valid_conds:
        return None
    # Keep grid readable (up to 4 columns); prefer first (baseline) + diverse interventions.
    shown = valid_conds[:4] if len(valid_conds) <= 4 else [valid_conds[0], valid_conds[1], valid_conds[2], valid_conds[-1]]

    grid = np.linspace(0.0, 100.0, n_bins)
    fig, axes = plt.subplots(
        len(DEPTH_BANDS), len(shown),
        figsize=(4.2 * len(shown), 3.1 * len(DEPTH_BANDS)),
        dpi=160, sharex=True, squeeze=False,
    )

    for col, cond in enumerate(shown):
        recs = by_cond.get(cond, [])
        int_marks, fb_marks = _mean_injection_positions_by_trigger(recs)
        for row, band in enumerate(DEPTH_BANDS):
            ax = axes[row][col]
            for key, label, color in REGION_PLOT_ORDER:
                curves = []
                for rec in recs:
                    c = _bin_curve(rec.get("attention_trace") or [], band, key, n_bins=n_bins)
                    if c is not None:
                        curves.append(c)
                if not curves:
                    continue
                mean_c = np.mean(curves, axis=0) * 100.0
                if float(mean_c.max()) < 0.25 and key in ("injected_image", "injected_other", "system"):
                    continue
                ls = "--" if key == "cot" else "-"
                ax.plot(grid, mean_c, label=label, color=color, linestyle=ls, linewidth=1.5)
            if int_marks or fb_marks:
                _draw_lookback_vlines(
                    ax, int_marks, fb_marks,
                    show_labels=(row == 0),
                    add_legend_labels=(row == 0),
                )
            if row == 0:
                ax.set_title(cond, fontsize=9.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{band.capitalize()}\nAttn (%)")
            if row == len(DEPTH_BANDS) - 1:
                ax.set_xlabel("Progress (%)")
            ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0][0].get_legend_handles_labels()
    # Collect union of legend items across all axes.
    seen_labels: dict[str, Any] = dict(zip(labels, handles))
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for li, hi in zip(l, h):
                seen_labels.setdefault(li, hi)
    if seen_labels:
        fig.legend(
            list(seen_labels.values()), list(seen_labels.keys()),
            loc="lower center", ncol=min(4, len(seen_labels)), fontsize=8.5, frameon=True,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_attention_stacked_bar(
    summary_conds: dict[str, dict[str, Any]],
    cond_order: list[str],
    out_path: Path,
) -> Path | None:
    plt = _import_plt()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160, sharey=True)
    x = np.arange(len(cond_order))
    any_data = False

    for ax, band in zip(axes, DEPTH_BANDS):
        bottom = np.zeros(len(cond_order), dtype=np.float64)
        for key, label, color in REGION_PLOT_ORDER:
            vals = []
            for c in cond_order:
                att = (summary_conds[c].get("attention") or {}).get(band) or {}
                vals.append(float(att.get(key, 0.0)) * 100.0)
            arr = np.array(vals, dtype=np.float64)
            if float(arr.max()) > 0.01:
                any_data = True
                ax.bar(x, arr, bottom=bottom, label=label, color=color, edgecolor="white", linewidth=0.3)
                bottom += arr
        ax.set_title(f"{band.capitalize()} Layers: Mean Region Share")
        ax.set_xticks(x)
        ax.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    if not any_data:
        plt.close(fig)
        return None

    axes[0].set_ylabel("Mean Attention Mass (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(handles)), fontsize=8.5)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_repeat_copy_attention(
    summary_conds: dict[str, dict[str, Any]],
    cond_order: list[str],
    out_path: Path,
) -> Path | None:
    """For Exp 4 (repeat_2/3/5), plot attention share per image copy across depth bands."""
    plt = _import_plt()
    multi_conds = []
    for c in cond_order:
        att = summary_conds[c].get("attention") or {}
        if any(att.get(b, {}).get("image_orig_per_copy") for b in DEPTH_BANDS):
            multi_conds.append(c)
    if not multi_conds:
        return None

    fig, axes = plt.subplots(1, len(multi_conds), figsize=(4.5 * len(multi_conds), 4.0), dpi=160, squeeze=False)
    for col, cond in enumerate(multi_conds):
        ax = axes[0][col]
        att = summary_conds[cond].get("attention") or {}
        n_copies = max(len(att.get(b, {}).get("image_orig_per_copy") or []) for b in DEPTH_BANDS)
        xs = np.arange(1, n_copies + 1)
        width = 0.25
        for idx_b, (band, color) in enumerate(zip(DEPTH_BANDS, ("#1f77b4", "#ff7f0e", "#2ca02c"))):
            vals = att.get(band, {}).get("image_orig_per_copy") or [0.0] * n_copies
            ax.bar(xs + (idx_b - 1) * width, [v * 100.0 for v in vals], width=width, label=band, color=color)
        ax.set_title(f"{cond}: Attention per Copy")
        ax.set_xlabel("Image Copy Index")
        ax.set_xticks(xs)
        ax.set_ylabel("Attention Mass (%)")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_lookback_aligned_attention(
    by_cond: dict[str, list[dict[str, Any]]],
    cond_order: list[str],
    out_path: Path,
    pre_window: int = 64,
    post_window: int = 96,
    bin_size: int = 8,
) -> Path | None:
    """Align attention traces around the exact lookback point (Δstep = 0).

    Eliminates temporal smearing when different samples trigger lookback at
    different steps (e.g., 512t interval vs. pre-</think> fallback).
    """
    plt = _import_plt()
    inj_conds = [
        c for c in cond_order
        if any(r.get("injection_events") and r.get("attention_trace") for r in by_cond.get(c, []))
    ]
    if not inj_conds:
        return None

    edges = np.arange(-pre_window, post_window + bin_size, bin_size, dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160, sharey=False)

    n_interval_total = 0
    n_fallback_total = 0
    for c in inj_conds:
        for r in by_cond.get(c, []):
            for ev in r.get("injection_events") or []:
                if ev.get("trigger") == "think_end_fallback":
                    n_fallback_total += 1
                else:
                    n_interval_total += 1

    any_plotted = False
    for ax_idx, (ax, band) in enumerate(zip(axes, DEPTH_BANDS)):
        for cond in inj_conds:
            buckets: list[list[float]] = [[] for _ in range(len(centers))]
            for rec in by_cond.get(cond, []):
                trace = rec.get("attention_trace") or []
                events = rec.get("injection_events") or []
                if not trace or not events:
                    continue
                for ev in events:
                    ev_step = int(ev.get("step", 0))
                    for pt in trace:
                        b = pt.get(band)
                        if not b or "total_image" not in b:
                            continue
                        delta = int(pt["step"]) - ev_step
                        if -pre_window <= delta <= post_window:
                            bi = int(np.clip((delta + pre_window) // bin_size, 0, len(centers) - 1))
                            buckets[bi].append(float(b["total_image"]) * 100.0)
            xs = [centers[i] for i, vals in enumerate(buckets) if vals]
            ys = [float(np.mean(vals)) for vals in buckets if vals]
            if xs:
                any_plotted = True
                ax.plot(xs, ys, marker="o", markersize=3.2, linewidth=1.7, label=cond)

        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.6, alpha=0.9,
                   label=("Lookback Point (Δstep=0)" if ax_idx == 2 else None))
        ax.axvspan(0.0, post_window, color="#f9ebea", alpha=0.35, zorder=0)
        ymin, ymax = ax.get_ylim()
        if ymax > ymin:
            ax.text(2.0, ymax - (ymax - ymin) * 0.05, "Post-Lookback →",
                    color="#c0392b", fontsize=7.5, fontweight="bold", va="top")
        ax.set_title(f"{band.capitalize()} Layers: Lookback-Aligned")
        ax.set_xlabel("Relative Step from Lookback (Δstep = step − lookback_step)")
        ax.set_ylabel("Total Image Attention (%)")
        ax.grid(True, linestyle=":", alpha=0.5)

    if not any_plotted:
        plt.close(fig)
        return None

    axes[-1].legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    fig.suptitle(
        f"Image Attention Aligned at Exact Lookback Point (interval={n_interval_total}, pre-</think>={n_fallback_total})",
        fontsize=10.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _overlay_heatmap(rgb_arr: np.ndarray, grid_2d: np.ndarray, alpha: float = 0.52) -> np.ndarray:
    """Upsample a 2D attention grid to ``rgb_arr`` resolution and blend with inferno colormap."""
    plt = _import_plt()
    h, w, _ = rgb_arr.shape
    g = np.asarray(grid_2d, dtype=np.float32)
    gmin, gmax = float(g.min()), float(g.max())
    norm = (g - gmin) / (gmax - gmin) if gmax > gmin + 1e-8 else np.zeros_like(g)
    up = np.asarray(
        Image.fromarray((norm * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    cmap = plt.get_cmap("inferno")
    heat = (cmap(up)[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - alpha) * rgb_arr.astype(np.float32) + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


def plot_spatial_overlay_grid(
    root: Path,
    record: dict[str, Any],
    out_path: Path,
    max_cols: int = 4,
) -> Path | None:
    """Restore 2D shallow/mid/deep attention heatmaps onto the original image across steps."""
    spatial_rel = record.get("spatial_file")
    if not spatial_rel:
        return None
    npz_path = root / spatial_rel
    if not npz_path.is_file():
        return None

    data = np.load(npz_path, allow_pickle=False)
    if "maps" not in data:
        return None
    maps = data["maps"]  # (S, 3, H_m, W_m)
    steps = data["steps"] if "steps" in data else np.arange(maps.shape[0])
    phases = data["phases"] if "phases" in data else np.array([""] * maps.shape[0])
    if maps.shape[0] == 0:
        return None

    # Find preview RGB image (prefer condition preview or original preview).
    preview_rel = record.get("preview_file")
    rgb_img: Image.Image | None = None
    if preview_rel:
        cand = root / "samples" / preview_rel
        if cand.is_file():
            rgb_img = Image.open(cand).convert("RGB")
    if rgb_img is None:
        # Fallback: look for <safe_id>__orig.png or synthesize neutral canvas matching aspect ratio.
        img_sz = tuple(int(x) for x in data["image_size"]) if "image_size" in data else (384, 384)
        rgb_img = Image.new("RGB", (min(img_sz[0], 512), min(img_sz[1], 512)), color=(220, 220, 220))

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    n_snaps = maps.shape[0]
    events = record.get("injection_events") or []

    # Prioritize snapshots right around lookback points so lookback impact is immediately visible.
    if n_snaps <= max_cols:
        pick = list(range(n_snaps))
    else:
        priority: list[int] = [0]
        for idx_s, ph in enumerate(phases):
            if str(ph) in ("pre_lookback", "post_lookback", "post_inject"):
                priority.append(idx_s)
        priority.append(n_snaps - 1)
        priority = list(dict.fromkeys(priority))
        if len(priority) >= max_cols:
            # Keep first, lookback points, and last up to max_cols.
            pick = sorted(set([priority[0], *priority[1 : max_cols - 1], priority[-1]]))
        else:
            fill = np.linspace(0, n_snaps - 1, max_cols, dtype=int).tolist()
            pick = list(dict.fromkeys(priority + fill))[:max_cols]
            pick.sort()

    def _lookback_col_title(step_val: int, phase_val: str) -> str:
        for ev in events:
            ev_step = int(ev.get("step", -999))
            ev_idx = int(ev.get("injection_idx", 0)) + 1
            trig_short = "pre-</think>" if ev.get("trigger") == "think_end_fallback" else "512t"
            if phase_val == "pre_lookback" or step_val == ev_step - 1:
                return f"step {step_val}\n(pre-LB#{ev_idx})"
            if phase_val in ("post_lookback", "post_inject") and ev_step <= step_val <= ev_step + 4:
                return f"step {step_val}\n(POST-LB#{ev_idx} {trig_short})"
        return f"step {step_val}" + (f" ({phase_val})" if phase_val else "")

    plt = _import_plt()
    ncols = 1 + len(pick)
    fig, axes = plt.subplots(
        len(DEPTH_BANDS), ncols,
        figsize=(3.1 * ncols, 2.9 * len(DEPTH_BANDS)),
        dpi=140, squeeze=False,
    )

    for row, band in enumerate(DEPTH_BANDS):
        ax0 = axes[row][0]
        if row == 0:
            ax0.imshow(rgb_arr)
            ax0.set_title("Input Image", fontsize=8.5)
        elif row == 1 and "saliency_grid" in data:
            ax0.imshow(_overlay_heatmap(rgb_arr, data["saliency_grid"], alpha=0.55))
            ax0.set_title("Saliency Map", fontsize=8.5)
        elif row == 2 and "mask_grid" in data:
            ax0.imshow(_overlay_heatmap(rgb_arr, data["mask_grid"].astype(np.float32), alpha=0.45))
            ax0.set_title("Occluded Mask", fontsize=8.5)
        else:
            ax0.imshow(rgb_arr)
            ax0.set_title("Input", fontsize=8.5)
        ax0.set_ylabel(f"{band.capitalize()}", fontsize=9, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for c_idx, snap_i in enumerate(pick):
            ax = axes[row][c_idx + 1]
            ov = _overlay_heatmap(rgb_arr, maps[snap_i, row], alpha=0.55)
            ax.imshow(ov)
            if row == 0:
                ax.set_title(_lookback_col_title(int(steps[snap_i]), str(phases[snap_i])), fontsize=8.0)
            ax.set_xticks([])
            ax.set_yticks([])

    lb_desc = ""
    if events:
        parts = [
            f"#{int(ev.get('injection_idx', 0)) + 1}@{int(ev.get('step', 0))}"
            f"({'pre-</think>' if ev.get('trigger') == 'think_end_fallback' else 'interval'})"
            for ev in events
        ]
        lb_desc = " | Lookbacks: " + ", ".join(parts)

    title = (
        f"{record.get('id')} | {record.get('condition')} | "
        f"score={record.get('score')} pred={record.get('pred')} gold={record.get('gold')}{lb_desc}"
    )
    fig.suptitle(title, fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_plots(
    root: Path,
    by_cond: dict[str, list[dict[str, Any]]],
    summary_conds: dict[str, dict[str, Any]],
    cond_order: list[str],
    base_cond: str | None,
    *,
    max_spatial_plots: int = 6,
) -> list[Path]:
    """Generate all diagnostic charts into ``<root>/report/figures/``."""
    fig_dir = root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    created.append(
        plot_accuracy_and_length(summary_conds, cond_order, base_cond, fig_dir / "accuracy_and_length.png")
    )
    p2 = plot_image_attention_by_condition(by_cond, cond_order, fig_dir / "image_attention_by_condition.png")
    if p2:
        created.append(p2)
    p3 = plot_attention_region_evolution(by_cond, cond_order, fig_dir / "attention_region_evolution.png")
    if p3:
        created.append(p3)
    p4 = plot_attention_stacked_bar(summary_conds, cond_order, fig_dir / "attention_region_stacked_bar.png")
    if p4:
        created.append(p4)
    p5 = plot_repeat_copy_attention(summary_conds, cond_order, fig_dir / "repeat_copy_attention.png")
    if p5:
        created.append(p5)
    p6 = plot_lookback_aligned_attention(by_cond, cond_order, fig_dir / "lookback_aligned_attention.png")
    if p6:
        created.append(p6)

    # Render spatial overlay grids for up to ``max_spatial_plots`` sample-condition pairs.
    spatial_dir = fig_dir / "spatial_overlays"
    plotted = 0
    for cond in cond_order:
        for rec in by_cond.get(cond, []):
            if plotted >= max_spatial_plots:
                break
            if not rec.get("spatial_file"):
                continue
            fname = f"{Path(rec['spatial_file']).stem}.png"
            out_p = plot_spatial_overlay_grid(root, rec, spatial_dir / fname)
            if out_p is not None:
                created.append(out_p)
                plotted += 1
        if plotted >= max_spatial_plots:
            break
    return created
