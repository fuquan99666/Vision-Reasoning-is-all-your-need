"""Entity-specific retrieval for the static pool. Boxes always reference the source image."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, replace

from PIL import Image

from .evidence import EvidenceSpec
from .pool import compute_iou
from .saliency import CandidateRegion, SaliencyExpert, _connected_peak_boxes

Box = tuple[float, float, float, float]


def expand(box: Box, padding: float) -> Box:
    l, t, r, b = box
    dx, dy = padding * (r - l), padding * (b - t)
    return max(0., l - dx), max(0., t - dy), min(1., r + dx), min(1., b + dy)


def pixels(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    l, t, r, b = box
    return math.floor(l * w), math.floor(t * h), math.ceil(r * w), math.ceil(b * h)


def remap(box: Box, tile: tuple[int, int, int, int], size: tuple[int, int]) -> Box:
    w, h = size
    x, y, r, b = tile
    return ((x + box[0] * (r - x)) / w, (y + box[1] * (b - y)) / h,
            (x + box[2] * (r - x)) / w, (y + box[3] * (b - y)) / h)


@dataclass(frozen=True)
class Proposal:
    target: int
    box: Box
    query: str
    source: str
    score: float
    semantic: float | None = None
    context: float | None = None
    rank: float = 0.0
    refined_local: bool = False
    core_similarity: float | None = None
    context_similarity: float | None = None

    def eligible(self, cfg) -> bool:
        if self.refined_local:
            return self.score >= max(cfg.candidate_threshold, cfg.box_threshold - .05)
        return self.score >= (cfg.siglip_z_threshold if self.source == "siglip" else cfg.box_threshold)


def _context_score(box: Box, owner: Box, *, centered=False) -> float:
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if centered:
        l, t, r, b = owner
        return max(0., 1. - math.hypot((x - (l+r)/2) / max(.001, r-l),
                                       (y - (t+b)/2) / max(.001, b-t)))
    l, t, r, b = expand(owner, .15)
    dist = math.hypot(max(l - x, x - r, 0.), max(t - y, y - b, 0.))
    return max(0., 1. - dist / max(.01, math.hypot(r - l, b - t)))


def _nms(rows: list[Proposal], threshold: float) -> list[Proposal]:
    selected = []
    for row in sorted(rows, key=lambda p: -p.score):
        if all(compute_iou(row.box, other.box) < threshold for other in selected):
            selected.append(row)
            if len(selected) == 5:
                break
    return selected


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _trigger(rows: list[Proposal], cfg, refine: bool, policy: str) -> str | None:
    """Classify the global evidence before local detections can alter it."""
    if not rows:
        return "no_box"
    best = max(rows, key=lambda c: c.score)
    if not best.eligible(cfg):
        return "below_threshold"
    if not refine:
        return None
    if best.score < .50:
        return "low_confidence"
    l, t, r, b = best.box
    if policy != "adaptive" and (r - l) * (b - t) < .001:
        return "tiny"
    return None


def _refined_rank(row: Proposal, context: float | None) -> float:
    # A fixed slope avoids giving a near-tie the entire semantic weight via min-max.
    # Centering is immaterial to ordering, but keeps scores easy to inspect.
    score = row.score
    if row.semantic is not None:
        score += 10 * (row.semantic - .08)
    if context is not None:
        score += .25 * (context - .5)
    return score


class EvidenceRetriever(SaliencyExpert):
    def _detect(self, image, queries):
        return self._detect_gdino(image, queries, box_threshold=min(self.cfg.candidate_threshold,
                                                                  self.cfg.box_threshold))

    def propose(self, image: Image.Image, spec: EvidenceSpec, *, trace: dict | None = None) -> list[Proposal]:
        start = time.perf_counter()
        if not spec.targets:
            return []
        cfg = self.cfg
        if cfg.saliency_backend not in {"gdino_siglip", "gdino_only"}:
            raise ValueError("Static retrieval requires gdino_siglip or gdino_only")
        targets = spec.targets
        refine = cfg.refine_attributes and spec.evidence_type == "attribute"
        policy = cfg.refinement_policy if refine else "full"
        groups = [[] for _ in targets]
        owners = [[] for _ in targets]
        queries = list(dict.fromkeys(q for t in targets for q in (*t.detector_queries, t.context_entity) if q))

        def add(i: int, cand: CandidateRegion, tile=None):
            box = remap(cand.bbox, tile, image.size) if tile else cand.bbox
            if (box[2] - box[0]) * image.width < 8 or (box[3] - box[1]) * image.height < 8:
                return
            groups[i].append(Proposal(i, box, cand.query, "gdino_local" if tile else "gdino", cand.score,
                                      refined_local=refine and tile is not None))

        for cand in self._detect(image, queries):
            label = _words(cand.query)
            matches = []
            for i, target in enumerate(targets):
                if target.context_entity and _words(target.context_entity) <= label:
                    owners[i].append(cand.bbox)
                if _words(target.entity) <= label:
                    matches.append(i)
            if len(matches) > 1:
                matches = [i for i in matches if _words(targets[i].detector_queries[-1]) <= label]
            if len(matches) == 1:
                add(matches[0], cand)

        triggers = {}
        for i, target in enumerate(targets):
            if not groups[i] and len(queries) > 1:
                # Grounding DINO may return partial or merged labels. Query each unresolved role alone.
                for cand in self._detect(image, [target.detector_queries[-1]]):
                    add(i, cand)
            reason = _trigger(groups[i], cfg, refine, policy)
            if reason:
                triggers[i] = reason

        missing = list(triggers)
        global_end = time.perf_counter()
        tile_end = global_end
        calls = 0
        weak = []
        use_siglip = cfg.saliency_backend == "gdino_siglip"
        search = cfg.local_search and use_siglip and not (refine and policy == "off")
        if missing and search:
            tiles = self.tile_boxes(*image.size)
            # A globally eligible box rules out the heatmap fallback. Only fine tiles
            # participate in attribute search, so skip encoding the five unused views.
            offset = 5 if policy == "adaptive" and all(triggers[i] == "low_confidence" for i in missing) else 0
            sims = self.similarities([image.crop(b) for b in tiles[offset:]],
                                     [targets[i].semantic_query for i in missing])
            tile_end = time.perf_counter()
            for col, i in enumerate(missing):
                selected = []
                global_rows = tuple(groups[i])
                # For small objects prefer the fine grid. Keep the coarse tiles as context
                # for the semantic heatmap, even when only fine crops are re-detected.
                indices = range(5 if refine else 1, len(tiles))
                for idx in sorted(indices, key=lambda k: -sims[k-offset, col]):
                    tile = tiles[idx]
                    if any(compute_iou(tile, old) >= .5 for old in selected):
                        continue
                    selected.append(tile)
                    calls += 1
                    for cand in self._detect(image.crop(tile), [targets[i].detector_queries[-1]]):
                        add(i, cand, tile)
                    if refine:
                        if policy == "adaptive" and any(
                            local.score >= .5 and old.eligible(cfg) and compute_iou(local.box, old.box) >= .5
                            for local in groups[i][len(global_rows):] for old in global_rows
                        ):
                            break
                        if len(selected) >= (2 if policy == "top2" else 4):
                            break
                    elif len(selected) == 2 or any(c.eligible(cfg) for c in groups[i]):
                        break
                if not any(c.eligible(cfg) for c in groups[i]) and spec.evidence_type in {"ocr", "attribute"}:
                    heatmap = self.tile_heatmap(*image.size, tiles, sims[:, col])
                    peaks = _connected_peak_boxes(heatmap, z_threshold=cfg.siglip_z_threshold,
                                                  query=targets[i].semantic_query, source="siglip",
                                                  img_idx=0, max_boxes=1)
                    weak.extend(Proposal(i, c.bbox, c.query, "siglip", c.score) for c in peaks
                                if c.score >= cfg.siglip_z_threshold)

        local_end = time.perf_counter()
        groups = [_nms(g, cfg.iou_dedup_threshold) for g in groups]
        rows = [c for g in groups for c in g]
        if rows and use_siglip and cfg.semantic_rerank:
            crops = [image.crop(pixels(expand(c.box, pad), image.size)) for c in rows for pad in (0., .5)]
            texts = [q for t in targets for q in (t.entity, t.semantic_query)]
            sim = self.similarities(crops, texts)
            rows = [replace(c, core_similarity=float(sim[2*j, 2*c.target]),
                            context_similarity=float(sim[2*j+1, 2*c.target+1]),
                            semantic=float((sim[2*j, 2*c.target] + sim[2*j+1, 2*c.target+1]) / 2))
                    for j, c in enumerate(rows)]
        ranked = []
        for c in rows:
            context = max((_context_score(c.box, b, centered=refine) for b in owners[c.target]), default=None)
            if refine:
                ranked.append(replace(c, rank=_refined_rank(c, context), context=context))
                continue
            values = [p.semantic for p in rows if p.target == c.target and p.semantic is not None]
            score, weight = .5 * c.score, .5
            if values and max(values) - min(values) > 1e-6:
                score += .3 * (c.semantic - min(values)) / (max(values) - min(values))
                weight += .3
            if context is not None:
                score += .2 * context
                weight += .2
            ranked.append(replace(c, rank=score / weight, context=context))
        # A tile z-score is never compared numerically with a detector confidence.
        if trace is not None:
            trace.update(triggers=list(triggers.values()), calls=calls,
                         global_ms=(global_end-start)*1000, tile_ms=(tile_end-global_end)*1000,
                         local_ms=(local_end-tile_end)*1000, rank_ms=(time.perf_counter()-local_end)*1000)
        return ranked + weak
