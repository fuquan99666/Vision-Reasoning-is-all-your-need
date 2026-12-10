"""Dual-layer Structured Visual Pool and Write Gate (Module 1).

Synchronizes:
  - CPU metadata layer ``P_img``: high-resolution crop image, normalized bbox, padded bbox,
    triggering query phrase, saliency confidence, and admission step ``t_added``.
  - GPU KV/feature layer ``P_vis``: ViT ``image_embeds`` + ``deepstack_embeds``, active KV
    column indices, and Stage-4 initial fp32 Key snapshots + sparse 3D coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .config import SavpConfig
from .saliency import CandidateRegion


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def pad_and_crop_highres(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    *,
    padding_ratio: float = 0.10,
    min_side: int = 224,
    max_pixels: int = 524288,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Crop from the full-resolution image with contextual padding and aspect-safe scaling."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = bbox
    bw = max(1e-4, x2 - x1)
    bh = max(1e-4, y2 - y1)
    px1 = max(0.0, x1 - bw * padding_ratio)
    py1 = max(0.0, y1 - bh * padding_ratio)
    px2 = min(1.0, x2 + bw * padding_ratio)
    py2 = min(1.0, y2 + bh * padding_ratio)

    left = max(0, min(w - 1, int(math.floor(px1 * w))))
    top = max(0, min(h - 1, int(math.floor(py1 * h))))
    right = max(left + 1, min(w, int(math.ceil(px2 * w))))
    bottom = max(top + 1, min(h, int(math.ceil(py2 * h))))

    crop = rgb.crop((left, top, right, bottom))
    cw, ch = crop.size
    # Upscale tiny regions so ViT obtains crisp patch detail without altering aspect ratio.
    if min(cw, ch) < min_side and min(cw, ch) > 0:
        up = float(min_side) / float(min(cw, ch))
        nw = max(1, round(cw * up))
        nh = max(1, round(ch * up))
        if nw * nh <= max_pixels:
            crop = crop.resize((nw, nh), Image.BICUBIC)
            cw, ch = crop.size

    if cw * ch > max_pixels:
        down = math.sqrt(float(max_pixels) / float(cw * ch))
        nw = max(16, round(cw * down))
        nh = max(16, round(ch * down))
        crop = crop.resize((nw, nh), Image.BICUBIC)

    return crop, (round(px1, 4), round(py1, 4), round(px2, 4), round(py2, 4))


@dataclass
class CropSlot:
    """Single slot in the dual-layer visual pool (CPU metadata + GPU KV/feature state)."""

    slot_id: int
    img_idx: int
    crop_img: Image.Image
    bbox: tuple[float, float, float, float]
    padded_bbox: tuple[float, float, float, float]
    query: str
    score: float
    source: str
    t_added: int
    area_ratio: float
    mounted: bool = False

    # GPU-side representations (populated on ViT encode + mount)
    image_embeds: Any = None
    deepstack_embeds: list[Any] | None = None
    grid_thw: Any = None
    kv_indices: list[int] = field(default_factory=list)
    orig_anchor_pos: float = 0.0
    span_3d: int = 1
    fp32_keys_by_layer: dict[int, Any] = field(default_factory=dict)


@dataclass
class GlobalVisualSlot:
    """Tracks the original image(s) inside the pool for Stage 4 Sink & 3D M-RoPE re-anchoring."""

    img_idx: int
    kv_indices: list[int] = field(default_factory=list)
    orig_anchor_pos: float = 0.0
    span_3d: int = 1
    grid_hw: tuple[int, int] | None = None
    saliency_map: Any = None
    sink_masked_indices: list[int] = field(default_factory=list)
    fp32_keys_by_layer: dict[int, Any] = field(default_factory=dict)
    image_embeds: Any = None
    deepstack_embeds: list[Any] | None = None
    grid_thw: Any = None


class StructuredVisualPool:
    """Manages global + dynamic crop visual slots with IoU dedup & bounded capacity."""

    def __init__(self, global_image: Image.Image, max_slots: int = 3) -> None:
        self.global_image = global_image
        self.max_slots = int(max_slots)
        self.global_slots: list[GlobalVisualSlot] = [GlobalVisualSlot(img_idx=0)]
        self.slots: list[CropSlot] = []
        self._next_slot_id: int = 1

    def try_admit(
        self,
        cand: CandidateRegion,
        *,
        step: int,
        cfg: SavpConfig,
        threshold_free_override: bool | None = None,
    ) -> tuple[bool, str, CropSlot | None]:
        """Run Write Gate checks and admit/upgrade a candidate crop slot if eligible."""
        top1_nogate = (
            cfg.threshold_free_top1
            if threshold_free_override is None
            else bool(threshold_free_override)
        )
        area = cand.area_ratio

        # 1. Area bounds (still reject completely degenerate boxes even in top1_nogate)
        if not top1_nogate:
            if area < cfg.min_area_ratio or area > cfg.max_area_ratio:
                return False, "area_out_of_bounds", None
        elif area < 1e-4 or area > 0.99:
            return False, "area_out_of_bounds", None

        # 2. Confidence gate (unless H3 threshold_free_top1 ablation is active)
        if not top1_nogate:
            if cand.source == "gdino" and cand.score < cfg.box_threshold:
                return False, "low_confidence", None
            if cand.source in ("siglip", "self_attn") and cand.score < cfg.siglip_z_threshold:
                return False, "low_confidence", None

        # 3. Overlap deduplication against existing slots
        for idx, existing in enumerate(self.slots):
            if existing.img_idx != cand.img_idx:
                continue
            iou = compute_iou(cand.bbox, existing.bbox)
            if iou >= cfg.iou_dedup_threshold:
                if not existing.mounted and cand.score > existing.score:
                    crop_img, padded_bbox = pad_and_crop_highres(
                        self.global_image,
                        cand.bbox,
                        padding_ratio=cfg.crop_padding_ratio,
                        min_side=cfg.crop_min_side,
                        max_pixels=cfg.crop_max_pixels,
                    )
                    upgraded = CropSlot(
                        slot_id=existing.slot_id,
                        img_idx=cand.img_idx,
                        crop_img=crop_img,
                        bbox=tuple(round(v, 4) for v in cand.bbox),  # type: ignore[arg-type]
                        padded_bbox=padded_bbox,
                        query=cand.query,
                        score=float(cand.score),
                        source=cand.source,
                        t_added=int(step),
                        area_ratio=round(area, 4),
                        mounted=False,
                    )
                    self.slots[idx] = upgraded
                    return True, "upgraded_unmounted", upgraded
                if existing.mounted and cand.score > existing.score + 0.15 and len(self.slots) < self.max_slots:
                    # Significantly sharper detection: keep existing KV slot untouched, admit new.
                    break
                return False, "duplicate_iou", None

        # 4. Capacity limit (replace weakest unmounted slot if full; never evict mounted KV slots)
        if len(self.slots) >= self.max_slots:
            unmounted = [
                (i, s) for i, s in enumerate(self.slots) if not s.mounted
            ]
            if not unmounted:
                return False, "pool_full", None
            weak_idx, weak_slot = min(unmounted, key=lambda pair: pair[1].score)
            if cand.score <= weak_slot.score:
                return False, "pool_full_lower_score", None
            crop_img, padded_bbox = pad_and_crop_highres(
                self.global_image,
                cand.bbox,
                padding_ratio=cfg.crop_padding_ratio,
                min_side=cfg.crop_min_side,
                max_pixels=cfg.crop_max_pixels,
            )
            replaced = CropSlot(
                slot_id=self._next_slot_id,
                img_idx=cand.img_idx,
                crop_img=crop_img,
                bbox=tuple(round(v, 4) for v in cand.bbox),  # type: ignore[arg-type]
                padded_bbox=padded_bbox,
                query=cand.query,
                score=float(cand.score),
                source=cand.source,
                t_added=int(step),
                area_ratio=round(area, 4),
                mounted=False,
            )
            self._next_slot_id += 1
            self.slots[weak_idx] = replaced
            return True, "replaced_unmounted", replaced

        crop_img, padded_bbox = pad_and_crop_highres(
            self.global_image,
            cand.bbox,
            padding_ratio=cfg.crop_padding_ratio,
            min_side=cfg.crop_min_side,
            max_pixels=cfg.crop_max_pixels,
        )
        slot = CropSlot(
            slot_id=self._next_slot_id,
            img_idx=cand.img_idx,
            crop_img=crop_img,
            bbox=tuple(round(v, 4) for v in cand.bbox),  # type: ignore[arg-type]
            padded_bbox=padded_bbox,
            query=cand.query,
            score=float(cand.score),
            source=cand.source,
            t_added=int(step),
            area_ratio=round(area, 4),
            mounted=False,
        )
        self._next_slot_id += 1
        self.slots.append(slot)
        return True, "admitted", slot

    def pending_unmounted_slots(self) -> list[CropSlot]:
        return [s for s in self.slots if not s.mounted]

    def all_visual_kv_indices(self, span_tracker: Any | None = None) -> list[int]:
        """Return sorted unique KV positions belonging to global + mounted crop visual tokens."""
        indices: set[int] = set()
        if span_tracker is not None:
            indices.update(span_tracker.regions.get("image_orig", []))
            indices.update(span_tracker.regions.get("injected_image", []))
        for g in self.global_slots:
            indices.update(g.kv_indices)
        for s in self.slots:
            if s.mounted:
                indices.update(s.kv_indices)
        return sorted(indices)

    def all_sink_masked_indices(self) -> list[int]:
        out: list[int] = []
        for g in self.global_slots:
            out.extend(g.sink_masked_indices)
        return sorted(set(out))

    def to_meta_list(self) -> list[dict[str, Any]]:
        return [
            {
                "slot_id": s.slot_id,
                "img_idx": s.img_idx,
                "bbox": list(s.bbox),
                "padded_bbox": list(s.padded_bbox),
                "query": s.query,
                "score": round(s.score, 4),
                "source": s.source,
                "t_added": s.t_added,
                "area_ratio": s.area_ratio,
                "mounted": s.mounted,
                "crop_size": list(s.crop_img.size),
                "n_kv_tokens": len(s.kv_indices),
            }
            for s in self.slots
        ]
