"""Paired, intention-to-treat analysis for the static visual pool."""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..core.stats import bootstrap_delta_ci, mcnemar


def _size(plan):
    if not plan["box"]:
        return None
    l, t, r, b = plan["box"]
    return r - l, b - t


def _compare(rows, ids, treatment, control):
    a = {i: rows[control][i]["score"] for i in ids}
    b = {i: rows[treatment][i]["score"] for i in ids}
    rescued, hurt, p = mcnemar(a, b)
    ci = bootstrap_delta_ci([(b[i], a[i]) for i in ids], n_boot=10000, seed=0)
    return {
        "n": len(ids),
        "delta_pp": round(100 * (rescued - hurt) / len(ids), 2),
        "ci95_pp": [round(100 * x, 2) for x in ci],
        "exact_p": p if rescued + hurt else 1.,
        "rescued": [i for i in ids if b[i] > a[i]],
        "hurt": [i for i in ids if b[i] < a[i]],
    }


def analyze_phase1(records):
    conditions = ("savp_static", "random_crop", "baseline")
    rows = {c: {} for c in conditions}
    for rec in records:
        c, i = rec["condition"], rec["id"]
        if c in rows:
            if i in rows[c]:
                raise ValueError(f"Duplicate Phase 1 record {i}/{c}")
            rows[c][i] = rec
    static, random, baseline = rows.values()
    if static.keys() != random.keys() or (baseline and baseline.keys() != static.keys()) or not static:
        raise ValueError("Phase 1 requires identical nonempty sample sets")
    ids = sorted(static)
    active = []
    for i in ids:
        a, b = static[i], random[i]
        x, y = a["crop_plan"], b["crop_plan"]
        fields = ("image_size", "global_tokens", "reason", "output_size", "crop_tokens")
        expected = [x["global_tokens"]]
        if x["reason"] == "accepted":
            expected.append(x["crop_tokens"])
            active.append(i)
        if (a["retrieval_key"] != b["retrieval_key"] or _size(x) != _size(y)
                or any(x[k] != y[k] for k in fields)
                or bool(x["box"]) != (len(expected) == 2)
                or any(r["visual_token_counts"] != expected for r in (a, b))
                or (baseline and baseline[i]["visual_token_counts"] != expected[:1])):
            raise ValueError(f"Unmatched retrieval or visual budget for {i}")

    groups = {"all": ids, "admitted": active}
    for i in ids:
        groups.setdefault(static[i]["evidence_type"], []).append(i)
    pairs = [("savp_static", "random_crop")]
    if baseline:
        pairs.extend([("savp_static", "baseline"), ("random_crop", "baseline")])
    comparisons = {
        group: {f"{t} - {c}": _compare(rows, subset, t, c) for t, c in pairs}
        for group, subset in groups.items() if subset
    }
    timings = {}
    for cond, items in rows.items():
        if not items:
            continue
        def avg(field):
            return round(float(np.mean([r.get(field, 0) for r in items.values()])), 3)
        timings[cond] = {
            "retrieval_ms": avg("retrieval_ms"), "prefill_ms": avg("prefill_ms"),
            "vision_ms": avg("vision_ms") if all(r.get("vision_ms") is not None for r in items.values()) else None,
            "mean_s": avg("elapsed_s"),
            "p95_s": round(float(np.percentile([r["elapsed_s"] for r in items.values()], 95)), 3),
            "hit_max_tokens": sum(bool(r.get("hit_max_tokens")) for r in items.values()),
            "incomplete_think": sum(bool(r.get("incomplete_think")) for r in items.values()),
            "unparsed": sum(r.get("pred") is None for r in items.values()),
        }
    return {
        "n": len(ids), "admitted": len(active),
        "decisions": dict(Counter(static[i]["crop_plan"]["reason"] for i in ids)),
        "mean_crop_tokens": round(sum(static[i]["crop_plan"]["crop_tokens"] for i in ids) / len(ids), 2),
        "random_mean_iou_admitted": (round(float(np.mean([random[i]["crop_plan"]["random_iou"]
                                                         for i in active])), 4) if active else None),
        "comparisons": comparisons, "timing": timings,
    }


def render_phase1(results):
    lines = [
        "# Phase 1 paired comparisons", "",
        f"Admitted {results['admitted']}/{results['n']}. Decisions {results['decisions']}.",
        f"Mean extra tokens per question {results['mean_crop_tokens']}. "
        f"Mean random/static IoU on admitted questions {results['random_mean_iou_admitted']}.", "",
        "Primary comparison is savp_static − random_crop on all questions, including fallbacks. "
        "The other rows are exploratory. Bootstrap resamples paired IDs 10,000 times with seed 0.", "",
        "| Set | Contrast | n | Δ pp | 95% CI | Exact McNemar p | Rescued | Hurt |",
        "|---|---|---:|---:|---|---:|---|---|",
    ]
    for group, comparisons in results["comparisons"].items():
        for name, v in comparisons.items():
            lines.append(f"| {group} | {name} | {v['n']} | {v['delta_pp']:+.2f} | "
                         f"{v['ci95_pp']} | {v['exact_p']:.4g} | "
                         f"{', '.join(v['rescued']) or '—'} | {', '.join(v['hurt']) or '—'} |")
    lines.extend([
        "", "Both crop arms include the original retrieval time even on cache hits. "
        "Totals estimate uncached cost and can include cold starts. Prefill includes vision encoding.", "",
        "| Arm | Retrieval ms | Prefill ms | Vision ms | Mean s | P95 s | Hit limit | Open think | Unparsed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for c, t in results["timing"].items():
        vision = t["vision_ms"] if t["vision_ms"] is not None else "—"
        lines.append(f"| {c} | {t['retrieval_ms']} | {t['prefill_ms']} | {vision} | {t['mean_s']} | "
                     f"{t['p95_s']} | {t['hit_max_tokens']} | {t['incomplete_think']} | {t['unparsed']} |")
    return "\n".join(lines) + "\n"
