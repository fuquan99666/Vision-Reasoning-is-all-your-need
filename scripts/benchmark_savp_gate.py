"""Paired GPU timings for questions on which the proposed gate changes the input."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from vreason.config import load_experiment_config
from vreason.core.method import RunContext
from vreason.diagnostics.datasets import load_diagnostic_dataset, materialize_samples
from vreason.diagnostics.methods import _build_record
from vreason.savp.evidence_gate import apply_evidence_gate
from vreason.savp.methods import _load_savp_engine
from vreason.savp.phase1 import Phase1


def benchmark(root, gpu, reverse):
    config = "configs/savp/phase15_dev45.json"
    cfg = load_experiment_config(config, overrides={"runtime": {"gpu": gpu},
                                                    "savp": {"evidence_gate": "off"}})
    gate = load_experiment_config(config, overrides={} if reverse else {"savp": {"gate_detector_min": .50}}).savp
    model = "Qwen3-VL-8B-Thinking"
    ctx = RunContext("savp_cot", cfg, Path("models") / model, root)
    samples = load_diagnostic_dataset(cfg, defer_images=True)
    if len(samples) != 45 or len({s.id for s in samples}) != 45:
        raise ValueError("Expected 45 unique development questions")
    engine = _load_savp_engine(ctx)
    import torch
    phase = Phase1(cfg, engine.processor, root, engine.device)
    count = 0
    filename = "paired_conservative.jsonl" if reverse else "paired_gpu.jsonl"
    with (root / filename).open("w") as out:
        for s in materialize_samples(samples):
            item = phase.retrieve(s)
            full = item.plan
            gated = apply_evidence_gate(full, item.spec, gate)
            if gated.box == full.box:
                continue
            arms = [("full", full), ("combined", gated)]
            if count == 0:
                for _, plan in arms:
                    engine.generate(question=s.question, images=[s.image], cfg=cfg,
                                    condition="savp_static", crop_plan=plan, max_new_tokens=2)
            if bool(count % 2) != reverse:
                arms.reverse()
            for name, plan in arms:
                torch.cuda.synchronize()
                start = perf_counter()
                run = engine.generate(question=s.question, images=[s.image], cfg=cfg,
                                      condition="savp_static", crop_plan=plan)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                rec = _build_record(sample=s, condition=name, model_name=model, method="savp_cot",
                                    res=run.diag, cfg=cfg, elapsed_s=elapsed,
                                    extra={**run.extra_metrics, "crop_plan": asdict(plan)})
                print(s.id, name, rec["score"], rec["generated_tokens"], round(elapsed, 2), flush=True)
                print(json.dumps(rec), file=out, flush=True)
            count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--conservative", action="store_true",
                        help="Verify the 0.35 detector setting with reversed arm order")
    parser.add_argument("--root", type=Path, default=Path("results/savp_phase15"))
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    benchmark(args.root, args.gpu, args.conservative)
