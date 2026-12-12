"""Shared retrieval pass for offline inspection and paired static generation."""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import ImageDraw

from ..diagnostics.datasets import materialize_samples
from ..diagnostics.methods import _safe_name
from .evidence import EvidenceSpec, QuestionEvidenceParser
from .retrieval import EvidenceRetriever, Proposal, pixels
from .saliency import resolve_local_or_hf_model
from .static_pool import CropPlan, EvidenceCropPlanner


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _revision(name):
    path = Path(resolve_local_or_hf_model(name))
    return [str(path), [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted(path.glob("*")) if p.suffix in {".json", ".safetensors", ".bin"}]]


@dataclass
class Retrieval:
    key: str
    spec: EvidenceSpec
    candidates: list[Proposal]
    plan: CropPlan
    cache_hit: bool
    detection_ms: float
    planning_ms: float


class Phase1:
    def __init__(self, cfg, processor, folder: Path, device=None):
        self.cfg = cfg
        self.parser = QuestionEvidenceParser()
        self.planner = EvidenceCropPlanner(cfg, processor.image_processor)
        self.expert = EvidenceRetriever(cfg.savp, device=device)
        self.cache = Path(cfg.savp.retrieval_dir or folder) / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        s = cfg.savp
        # v2 retains both SigLIP views. Gate settings do not affect candidate generation.
        self.version = _hash([2, _revision(s.gdino_model), _revision(s.siglip_model),
                              s.saliency_backend, s.candidate_threshold, s.box_threshold,
                              s.text_threshold, s.siglip_z_threshold, s.iou_dedup_threshold,
                              s.local_search, s.semantic_rerank])
        if s.refine_attributes:
            self.version = _hash([self.version, "attribute-refinement-v2"])
            if s.refinement_policy != "full":
                self.version = _hash([self.version, s.refinement_policy, 1])

    def retrieve(self, sample) -> Retrieval:
        image = sample.image
        spec = self.parser.parse(sample.question)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        key = _hash([self.version, sample.id, image.size, digest, sample.question, asdict(spec)])
        path = self.cache / f"{key}.json"
        hit = True
        try:
            data = json.loads(path.read_text())
            proposals = [Proposal(**{**p, "box": tuple(p["box"])}) for p in data["candidates"]]
            elapsed = data["detection_ms"]
        except (OSError, ValueError, TypeError, KeyError):
            hit = False
            start = time.perf_counter()
            proposals = self.expert.propose(image, spec)
            elapsed = (time.perf_counter() - start) * 1000
            with NamedTemporaryFile(mode="w", dir=self.cache, delete=False) as f:
                json.dump({"detection_ms": elapsed, "candidates": [asdict(p) for p in proposals]}, f)
            os.replace(f.name, path)
        start = time.perf_counter()
        plan = self.planner.build(image, spec, proposals)
        return Retrieval(key, spec, proposals, plan, hit, elapsed, (time.perf_counter() - start)*1000)

    def for_condition(self, item: Retrieval, condition: str, sid: str) -> CropPlan:
        if condition == "random_crop":
            return self.planner.random_matched(item.plan, sid, self.cfg.diag.seed, self.cfg.savp.random_repeat)
        return item.plan


def _preview(sample, item, random_plan, path, cache_dir):
    im = sample.image.copy()
    im.thumbnail((1200, 900))
    draw = ImageDraw.Draw(im)
    for p in item.plan.selected:
        draw.rectangle(pixels(p.box, im.size), outline="yellow", width=2)
    for plan, color in [(random_plan, "magenta"), (item.plan, "lime")]:
        if plan.box:
            norm = tuple(a/b for a,b in zip(plan.box, sample.image.size * 2))
            draw.rectangle(pixels(norm, im.size), outline=color, width=3)
    im.save(path)
    slot = item.plan.slot(sample.image, cache_dir)
    if slot:
        slot.crop_img.save(path.with_name(path.stem + "_crop.png"))


def run_retrieval(ctx, samples, folder: Path):
    """No language model weights required. No answers in the inspection artifacts."""
    from ..core.backends.hf import load_processor

    ctx.set_gpu()
    phase = Phase1(ctx.cfg, load_processor(ctx.model_path), folder)
    previews = folder / "previews"
    previews.mkdir(exist_ok=True)
    suffix = f"_shard{ctx.shard_index}of{ctx.shard_count}" if ctx.shard_count > 1 else ""
    rows = {"evidence_specs": [], "candidates": [], "crop_plans": []}
    reasons = Counter()
    lines = ["# Phase 1 retrieval review", "", "Yellow marks the target, green the evidence crop and magenta the matched random crop.",
             "", "| ID | Type | Queries | Decision | Tokens | Density |", "|---|---|---|---|---:|---:|"]
    for i, sample in enumerate(materialize_samples(samples)):
        item = phase.retrieve(sample)
        plan = item.plan
        random_plan = phase.for_condition(item, "random_crop", sample.id)
        reasons[plan.reason] += 1
        base = {"id": sample.id, "key": item.key}
        rows["evidence_specs"].append({**base, **asdict(item.spec)})
        rows["candidates"].append({**base, "candidates": [asdict(c) for c in item.candidates],
                                   "cache_hit": item.cache_hit, "detection_ms": item.detection_ms})
        rows["crop_plans"].append({**base, "static": asdict(plan), "random": asdict(random_plan)})
        label = sample.id
        if i < ctx.cfg.diag.save_visual_samples:
            path = previews / f"{_safe_name(sample.id)}.png"
            _preview(sample, item, random_plan, path, phase.cache.parent)
            label = f"[{sample.id}](previews/{path.name})"
        terms = ", ".join(t.semantic_query for t in item.spec.targets)
        lines.append(f"| {label} | {item.spec.evidence_type} | {terms} | {plan.reason} | "
                     f"{plan.crop_tokens} | {plan.density_gain:.2f} |")
        ctx.logger.info("%s %s %s %d tokens", sample.id, terms, plan.reason, plan.crop_tokens)
    for stem, records in rows.items():
        (folder / f"{stem}{suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    lines.extend(["", f"Decisions: {dict(reasons)}", "Manually review target coverage separately from admission."])
    (folder / f"quality_report{suffix}.md").write_text("\n".join(lines) + "\n")
