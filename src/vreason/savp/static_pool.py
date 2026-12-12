"""Plan one evidence crop and a location-only counterfactual before VLM prefill."""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from dataclasses import dataclass, replace
from itertools import product

from PIL import Image, ImageOps

from .evidence import EvidenceSpec
from .evidence_gate import GateDecision, apply_evidence_gate
from .pool import CropSlot, compute_iou
from .retrieval import Proposal, expand, pixels


@dataclass(frozen=True)
class CropPlan:
    image_size: tuple[int, int]
    global_tokens: int
    reason: str
    selected: tuple[Proposal, ...] = ()
    # Half-open integer source coordinates are critical for exact random matching.
    box: tuple[int, int, int, int] | None = None
    output_size: tuple[int, int] | None = None
    crop_tokens: int = 0
    density_gain: float = 0.0
    random_iou: float | None = None
    gate: GateDecision | None = None

    def slot(self, image: Image.Image, cache_dir=None) -> CropSlot | None:
        if self.box is None:
            return None
        if image.size != self.image_size:
            raise ValueError("Source dimensions changed after retrieval")
        l, t, r, b = self.box
        rect = (l/image.width, t/image.height, r/image.width, b/image.height)
        source = image.crop(self.box).convert("RGB")
        crop = None
        if cache_dir:
            key = hashlib.sha256(str((1, source.size, self.output_size)).encode())
            key.update(source.tobytes())
            path = Path(cache_dir) / "crops" / (key.hexdigest() + ".png")
            try:
                with Image.open(path) as cached:
                    if cached.size == self.output_size:
                        crop = cached.convert("RGB")
            except (OSError, ValueError, SyntaxError):
                pass
        hit = crop is not None
        if not hit:
            crop = ImageOps.pad(source, self.output_size, method=Image.Resampling.BICUBIC,
                                color=(123, 117, 104))
            if cache_dir:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    crop.save(f, format="PNG")
                Path(f.name).replace(path)
        crop.info["savp_cache_hit"] = hit
        random_crop = self.random_iou is not None
        return CropSlot(
            slot_id=1, img_idx=0, crop_img=crop, bbox=rect, padded_bbox=rect,
            query="" if random_crop else " + ".join(c.query for c in self.selected),
            score=0. if random_crop else min(c.score for c in self.selected),
            source="random" if random_crop else "+".join(c.source for c in self.selected),
            t_added=0, area_ratio=(r-l)*(b-t)/(image.width*image.height),
        )


class EvidenceCropPlanner:
    def __init__(self, cfg, image_processor):
        self.cfg = cfg.savp
        self.processor = image_processor
        self.limits = dict(max_pixels=cfg.generation.max_pixels, min_pixels=cfg.generation.min_pixels)

    def tokens(self, size: tuple[int, int]) -> int:
        w, h = size
        ip = self.processor
        return ip.get_number_of_image_patches(h, w, self.limits) // (ip.merge_size ** 2)

    def build(self, image: Image.Image, spec: EvidenceSpec, proposals: list[Proposal]) -> CropPlan:
        cfg = self.cfg
        empty = CropPlan(image.size, self.tokens(image.size), spec.evidence_type)
        if not spec.targets:
            return empty
        groups = [[p for p in proposals if p.target == i and p.eligible(cfg)]
                  for i in range(len(spec.targets))]
        if not all(groups):
            return replace(empty, reason="missing_target")
        pairs = [pair for pair in product(*groups)
                 if len(pair) == 1 or compute_iou(pair[0].box, pair[1].box) < cfg.iou_dedup_threshold]
        if not pairs:
            return replace(empty, reason="ambiguous_pair")
        chosen = min(pairs, key=lambda pair: (-sum(p.rank for p in pair), tuple(p.box for p in pair)))
        xs, ys, xe, ye = zip(*(p.box for p in chosen))
        envelope = min(xs), min(ys), max(xe), max(ye)
        pad = {"relation": cfg.relation_padding, "ocr": cfg.ocr_padding}.get(
            spec.evidence_type, cfg.context_padding if spec.requires_context else cfg.attribute_padding)
        box = pixels(expand(envelope, pad), image.size)
        w, h = box[2] - box[0], box[3] - box[1]
        empty = replace(empty, selected=chosen)
        if min(w, h) < 8 or max(w, h) > 200 * min(w, h):
            return replace(empty, reason="invalid_geometry")
        fraction = w * h / (image.width * image.height)
        # Grow the source window for tiny targets instead of exceeding the zoom cap
        # when the processor enforces its minimum pixel count.
        unit = self.processor.patch_size * self.processor.merge_size
        side = math.ceil(math.sqrt(self.limits["min_pixels"]) / unit) * unit
        extent = math.ceil(side / cfg.static_max_zoom)
        if min(w, h) < extent:
            w, h = min(image.width, max(w, extent)), min(image.height, max(h, extent))
            l = max(0, min(image.width - w, (box[0] + box[2] - w) // 2))
            t = max(0, min(image.height - h, (box[1] + box[3] - h) // 2))
            box = l, t, l + w, t + h
            fraction = w * h / (image.width * image.height)
        if fraction > cfg.static_max_area:
            return replace(empty, reason="too_large")

        # Snap down to merged patches before resizing. Avoid a second resize by the processor.
        budget = min(cfg.crop_max_pixels, self.limits["max_pixels"])
        scale = min(cfg.static_max_zoom, math.sqrt(budget / (w*h)))
        output = (int(w * scale / unit) * unit, int(h * scale / unit) * unit)
        if min(output) < unit or math.prod(output) < self.limits["min_pixels"]:
            return replace(empty, reason="insufficient_source_pixels")
        count = self.tokens(output)
        gain = count / (fraction * empty.global_tokens)
        if gain < cfg.min_density_gain:
            return replace(empty, reason="low_density", density_gain=gain)
        plan = replace(empty, reason="accepted", box=box, output_size=output, crop_tokens=count,
                       density_gain=gain)
        return apply_evidence_gate(plan, spec, cfg)

    @staticmethod
    def random_matched(reference: CropPlan, sample_id: str, seed: int, repeat: int = 0) -> CropPlan:
        if not reference.box:
            return reference
        digest = hashlib.sha256(f"{seed}/{sample_id}/{repeat}".encode()).digest()
        rng = random.Random(digest)
        l, t, r, b = reference.box
        w, h = r-l, b-t
        x = rng.randint(0, reference.image_size[0] - w)
        y = rng.randint(0, reference.image_size[1] - h)
        shifted = (x, y, x+w, y+h)
        return replace(reference, box=shifted, selected=(), random_iou=compute_iou(shifted, reference.box))
