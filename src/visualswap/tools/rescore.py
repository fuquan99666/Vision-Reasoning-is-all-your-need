"""Offline re-scoring of VisualSwap outputs with corrected metadata."""

from __future__ import annotations

import json
from pathlib import Path

from ..data.visualswap import VS_SUBSETS, VisualSwapDataset
from ..paths import RESULTS_DIR
from ..scoring.visualswap import score_sample
from ..utils.jsonl import iter_jsonl


def rescore_visualswap(raw: str | Path, out: str | Path,
                       subsets: list[str] | None = None) -> dict:
    raw = Path(raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    subsets = subsets or list(VS_SUBSETS)
    counts = {}
    for model_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        if model_dir.name.startswith("smoke"):
            continue
        model_out = out / model_dir.name
        model_out.mkdir(parents=True, exist_ok=True)
        for sub in subsets:
            files = sorted(model_dir.glob(f"{sub}_exp*.jsonl"))
            if not files:
                continue
            ds = VisualSwapDataset(sub)
            meta = {ds.id(i): ds.get(i) for i in range(len(ds))}
            for p in files:
                exp = p.stem.rsplit("_exp", 1)[1]
                which = "exp2" if exp == "2" else ("exp3" if exp in ("3", "4") else "exp1")
                rows = []
                for r in iter_jsonl(p):
                    s = meta.get(r.get("id"))
                    if s is None or "output" not in r:
                        continue
                    sc, pred = score_sample(s, r["output"], which)
                    rows.append({**r, "pred": pred, "score": sc})
                with open(model_out / p.name, "w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                counts[f"{model_dir.name}/{p.name}"] = len(rows)
                print(f"{model_dir.name}/{p.name}: {len(rows)} rescored", flush=True)
    return counts


def default_paths():
    return RESULTS_DIR / "visualswap", RESULTS_DIR / "visualswap_rescored"
