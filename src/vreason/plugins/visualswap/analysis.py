"""VisualSwap main-protocol summary (exp1/exp3 degradation, inertia, multi-turn)."""

from __future__ import annotations

from pathlib import Path

from ...config import SummaryConfig
from ...core.records import StageRecord, load_records
from ...core.registry import register_analysis
from ...core.stats import bootstrap_delta_ci, mean, same_pred
from ...paths import RESULTS_DIR

SUBSETS = ["MathVista_MINI", "MathVerse_MINI", "MathVision", "MMMU_Pro_10c_COT"]
SHORT = {
    "MathVista_MINI": "MathVista",
    "MathVerse_MINI": "MathVerse",
    "MathVision": "MathVision",
    "MMMU_Pro_10c_COT": "MMMU-Pro",
}
MODELS = [
    ("Qwen3-VL-8B-Instruct", "Instruct"),
    ("Qwen3-VL-8B-Thinking", "Thinking"),
]
PAPER = {
    ("Qwen3-VL-8B-Instruct", "MathVista"): (82.5, 55.0, 27.5),
    ("Qwen3-VL-8B-Instruct", "MathVerse"): (70.5, 44.0, 26.5),
    ("Qwen3-VL-8B-Instruct", "MathVision"): (49.5, 31.0, 18.5),
    ("Qwen3-VL-8B-Instruct", "MMMU-Pro"): (74.0, 56.5, 17.5),
    ("Qwen3-VL-8B-Instruct", "Avg"): (69.1, 46.6, 22.5),
    ("Qwen3-VL-8B-Thinking", "MathVista"): (84.5, 36.5, 48.0),
    ("Qwen3-VL-8B-Thinking", "MathVerse"): (83.0, 29.5, 53.5),
    ("Qwen3-VL-8B-Thinking", "MathVision"): (56.0, 27.0, 29.0),
    ("Qwen3-VL-8B-Thinking", "MMMU-Pro"): (80.5, 53.5, 27.0),
    ("Qwen3-VL-8B-Thinking", "Avg"): (76.0, 36.6, 39.4),
}


def _load(path: Path) -> dict[str, StageRecord]:
    return load_records(path)


def summarize_model(model_dir: str | Path) -> dict:
    model_dir = Path(model_dir)
    res = {}
    for sub in SUBSETS:
        e1 = _load(model_dir / f"{sub}_exp1.jsonl")
        e2 = _load(model_dir / f"{sub}_exp2.jsonl")
        e3 = _load(model_dir / f"{sub}_exp3.jsonl")
        e4 = _load(model_dir / f"{sub}_exp4.jsonl")
        ids = sorted(set(e1) & set(e3))
        base = mean([e1[i].score for i in ids]) * 100 if ids else float("nan")
        probe = mean([e3[i].score for i in ids]) * 100 if ids else float("nan")
        mt_ids = [i for i in ids if i in e4]
        multiturn = mean([e4[i].score for i in mt_ids]) * 100 if mt_ids else float("nan")
        mod = (mean([e2[i].score for i in ids]) * 100
               if ids and all(i in e2 for i in ids) else float("nan"))
        cc = sum(e1[i].score == 1 and e3[i].score == 1 for i in ids)
        cw = sum(e1[i].score == 1 and e3[i].score == 0 for i in ids)
        wc = sum(e1[i].score == 0 and e3[i].score == 1 for i in ids)
        ww = sum(e1[i].score == 0 and e3[i].score == 0 for i in ids)
        ci_lo, ci_hi = bootstrap_delta_ci([(e1[i].score, e3[i].score) for i in ids])
        fails = [i for i in ids if e1[i].score == 1 and e3[i].score == 0]
        inertia_match = sum(same_pred(e3[i].pred, e2[i].pred) for i in fails if i in e2)
        res[sub] = {
            "n": len(ids), "base": base, "probe": probe, "delta": base - probe,
            "delta_ci95": [ci_lo * 100, ci_hi * 100],
            "inertia_fail": len(fails), "inertia_match": inertia_match,
            "multiturn": multiturn, "n_multiturn": len(mt_ids),
            "base_modified": mod,
            "unparsed_exp1": sum(e1[i].pred is None for i in ids),
            "unparsed_exp3": sum(e3[i].pred is None for i in ids),
            "base_correct_probe_correct": cc, "base_correct_probe_wrong": cw,
            "base_wrong_probe_correct": wc, "base_wrong_probe_wrong": ww,
        }
    vals = [res[s] for s in SUBSETS if res[s]["n"]]
    res["Avg"] = {
        "n": sum(v["n"] for v in vals),
        "base": mean([v["base"] for v in vals]),
        "probe": mean([v["probe"] for v in vals]),
        "delta": mean([v["delta"] for v in vals]),
        "delta_ci95": [mean([v["delta_ci95"][0] for v in vals]),
                       mean([v["delta_ci95"][1] for v in vals])],
        "inertia_fail": sum(v["inertia_fail"] for v in vals),
        "inertia_match": sum(v["inertia_match"] for v in vals),
        "multiturn": mean([v["multiturn"] for v in vals if v["n_multiturn"]]),
        "n_multiturn": sum(v["n_multiturn"] for v in vals),
        "base_modified": mean([v["base_modified"] for v in vals]),
        "unparsed_exp1": sum(v["unparsed_exp1"] for v in vals),
        "unparsed_exp3": sum(v["unparsed_exp3"] for v in vals),
        "base_correct_probe_correct": sum(v["base_correct_probe_correct"] for v in vals),
        "base_correct_probe_wrong": sum(v["base_correct_probe_wrong"] for v in vals),
        "base_wrong_probe_correct": sum(v["base_wrong_probe_correct"] for v in vals),
        "base_wrong_probe_wrong": sum(v["base_wrong_probe_wrong"] for v in vals),
    }
    return res


@register_analysis("visualswap")
def run(cfg: SummaryConfig | None = None) -> dict:
    cfg = cfg or SummaryConfig()
    root = Path(cfg.root) if cfg.root else RESULTS_DIR / "visualswap"
    models = list(cfg.models) if cfg.models else [m for m, _ in MODELS]
    variants = dict(MODELS)
    all_res = {}
    for name in models:
        d = root / name
        if not d.exists():
            continue
        r = summarize_model(d)
        if r["Avg"]["n"] == 0:
            continue
        all_res[name] = r

    print("## Local VisualSwap reproduction\n")
    print("| Model | Variant | MathVista Base/Probe/Δ | MathVerse Base/Probe/Δ | "
          "MathVision Base/Probe/Δ | MMMU-Pro Base/Probe/Δ | Avg Base/Probe/Δ |")
    print("|---|---|---|---|---|---|---|")
    for name, r in all_res.items():
        cells = [f"{r[s]['base']:.1f}/{r[s]['probe']:.1f}/{r[s]['delta']:.1f}"
                 for s in SUBSETS]
        a = r["Avg"]
        print(f"| {name} | {variants.get(name, '')} | " + " | ".join(cells) +
              f" | **{a['base']:.1f}/{a['probe']:.1f}/{a['delta']:.1f}** |")

    if cfg.paper:
        print("\n## Paper Table 2\n")
        print("| Model | Variant | MathVista | MathVerse | MathVision | MMMU-Pro | Avg |")
        print("|---|---|---|---|---|---|---|")
        for name, variant in MODELS:
            cells = []
            for sub in SUBSETS + ["Avg"]:
                p = PAPER.get((name, SHORT.get(sub, sub)))
                cells.append("—" if p is None else f"{p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f}")
            print(f"| {name} | {variant} | " + " | ".join(cells) + " |")

    print("\n## Multi-turn user intervention on MathVista\n")
    print("| Model | Variant | Base | Probe | Multi-turn | Probe→MT recovery |")
    print("|---|---|---|---|---|---|")
    for name, r in all_res.items():
        v = r["MathVista_MINI"]
        if v.get("n_multiturn"):
            print(f"| {name} | {variants.get(name, '')} | {v['base']:.1f} | "
                  f"{v['probe']:.1f} | {v['multiturn']:.1f} | "
                  f"+{v['multiturn'] - v['probe']:.1f} |")

    print("\n## Sanity: base on modified image (exp2) and transition counts\n")
    print("| Model | Avg Base(mod) | B✓P✓ | B✓P✗ (inertia) | Inertia rate | "
          "B✗P✓ | B✗P✗ | unparsed exp1/exp3 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in all_res.items():
        a = r["Avg"]
        denom = a["base_correct_probe_correct"] + a["base_correct_probe_wrong"]
        rate = a["base_correct_probe_wrong"] / denom * 100 if denom else float("nan")
        print(f"| {name} | {a['base_modified']:.1f} | {a['base_correct_probe_correct']} | "
              f"{a['base_correct_probe_wrong']} | {rate:.1f}% | "
              f"{a['base_wrong_probe_correct']} | {a['base_wrong_probe_wrong']} | "
              f"{a['unparsed_exp1']}/{a['unparsed_exp3']} |")

    print("\n## Inertia consistency: probe prediction equals the modified-image answer\n")
    print("| Model | B✓P✗ | of which = modified answer | consistency |")
    print("|---|---|---|---|")
    for name, r in all_res.items():
        a = r["Avg"]
        n, m = a["inertia_fail"], a["inertia_match"]
        cell = f"{100 * m / n:.1f}%" if n else "—"
        print(f"| {name} | {n} | {m} | {cell} |")
    return all_res
