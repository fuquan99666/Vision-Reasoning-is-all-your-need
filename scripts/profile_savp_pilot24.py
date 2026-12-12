"""Time uncached retrieval on the fixed pilot, including all fallback questions."""
import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vreason.config import load_experiment_config
from vreason.core.backends.hf import load_processor
from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.retrieval import EvidenceRetriever
from vreason.savp.static_pool import EvidenceCropPlanner

CONFIG = "configs/savp/phase1_static.json"
PILOT = Path("results/savp_plan/pilot24.jsonl")
POLICIES = ("full", "off", "adaptive", "top2")


def summarize(records):
    metrics = {}
    for kind in ("attribute", "relation"):
        for policy in POLICIES if kind == "attribute" else ("full",):
            group = [r for r in records if r["kind"] == kind and r["policy"] == policy]
            first = [r for r in group if r["repeat"] == 0]
            times = {k: round(float(np.mean([r[k] for r in group])), 2)
                     for k in ("global_ms", "tile_ms", "local_ms", "rank_ms", "total_ms")}
            times["p95_ms"] = round(float(np.percentile([r["total_ms"] for r in group], 95)), 2)
            metrics[kind + "/" + policy] = dict(n=len(first), triggered=sum(r["calls"] > 0 for r in first),
                                                calls=sum(r["calls"] for r in first), **times)
    return metrics


def profile(root, repeats):
    cfg = load_experiment_config(CONFIG, overrides={"savp": {"refine_attributes": True}})
    parser = QuestionEvidenceParser()
    samples = [json.loads(row) for row in PILOT.read_text().splitlines()]
    if len(samples) != 24 or len({s["question_id"] for s in samples}) != 24:
        raise ValueError("Expected the 24 unique pilot samples")
    processor = load_processor("models/Qwen3-VL-8B-Thinking")
    planner = EvidenceCropPlanner(cfg, processor.image_processor)
    experts = {p: EvidenceRetriever(replace(cfg.savp, refinement_policy=p), device="cuda:0") for p in POLICIES}
    root.mkdir(parents=True, exist_ok=True)
    records = []
    # Warm the detector, tile encoder and reranker. No retrieval or crop cache.
    with Image.open(Path("data/vstar") / samples[0]["image"]) as raw:
        experts["full"].propose(raw.convert("RGB"), parser.parse(samples[0]["question"]))
    with (root / "profiles.jsonl").open("w") as f:
        for rep in range(repeats):
            for idx, sample in enumerate(samples):
                sid = "VStarBench_" + str(sample["question_id"])
                spec = parser.parse(sample["question"])
                with Image.open(Path("data/vstar") / sample["image"]) as raw:
                    image = raw.convert("RGB")
                # Relations have no policy branch. Run once per repeat as an invariant control.
                order = POLICIES if spec.evidence_type == "attribute" else ("full",)
                start = idx % len(order)
                order = order[start:] + order[:start]
                if rep % 2:
                    order = order[::-1]
                for policy in order:
                    row = dict(id=sid, repeat=rep, policy=policy, kind=spec.evidence_type)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    candidates = experts[policy].propose(image, spec, trace=row)
                    torch.cuda.synchronize()
                    row["total_ms"] = (time.perf_counter() - t0) * 1000
                    row["plan"] = asdict(planner.build(image, spec, candidates))
                    records.append(row)
                    print(json.dumps(row), file=f, flush=True)
                print(rep, sid, flush=True)
    summary = summarize(records)
    (root / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--repeats", type=int, default=2)
    options = args.parse_args()
    if options.repeats < 1:
        args.error("repeats must be positive")
    profile(options.root, options.repeats)
