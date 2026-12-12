"""External language-vision saliency expert (Grounding DINO + SigLIP-2) & H3 baselines.

Design highlights:
  - Pure HuggingFace ``transformers`` (no C++ GroundingDINO CUDA ops compilation, no SAM).
  - Resolves ``MODELS_DIR / <repo_name>`` first for offline GPU clusters, falling back to HF hub.
  - SigLIP-2 continuous 2D heatmap uses a single batched 1x1 + 2x2 + 3x3 multi-scale tile
    similarity forward (13 tiles in 1 batch), avoiding attention-pooling projection mismatches.
  - Zero-download built-in modes (``self_attn``, ``grid``, ``random``, ``none``) support
    offline CPU tests and H3 falsification ablations.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import time
import tempfile
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..paths import MODELS_DIR
from .config import SavpConfig


@dataclass(frozen=True)
class CandidateRegion:
    """Normalized ``[0, 1]`` bounding box candidate proposed for the Visual Pool."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) normalized
    score: float
    query: str
    source: str  # gdino | siglip | self_attn | grid | random
    img_idx: int = 0

    @property
    def area_ratio(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class SaliencyOutput:
    candidates: list[CandidateRegion]
    heatmap: np.ndarray | None  # float32 (H_s, W_s) in [0, 1]
    latency_ms: float
    backend_used: str
    cache_hit: bool = False


def resolve_local_or_hf_model(model_id_or_path: str, models_dir: Path | None = None) -> str:
    """Resolve an explicit path or ``MODELS_DIR/<model_name>`` before falling back to HF ID."""
    p = Path(model_id_or_path)
    if p.exists():
        return str(p)
    mdir = models_dir if models_dir is not None else MODELS_DIR
    candidate = mdir / p.name
    if candidate.exists():
        return str(candidate)
    return model_id_or_path


def _connected_peak_boxes(
    heatmap: np.ndarray,
    *,
    z_threshold: float,
    query: str,
    source: str,
    img_idx: int = 0,
    max_boxes: int = 3,
) -> list[CandidateRegion]:
    """Extract bounding boxes around Z-score peaks in a 2D saliency heatmap (pure NumPy)."""
    h, w = heatmap.shape
    if h == 0 or w == 0:
        return []
    arr = np.asarray(heatmap, dtype=np.float32)
    mu = float(arr.mean())
    sigma = max(float(arr.std()), 1e-5)
    zmap = (arr - mu) / sigma
    mask = zmap >= float(z_threshold)
    if not np.any(mask):
        # Soft fallback: take top 15% peak only if max z > 1.2 (avoids uniform noise).
        if float(zmap.max()) < 1.2:
            return []
        thr = float(np.quantile(zmap, 0.85))
        mask = zmap >= thr

    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[float, tuple[float, float, float, float]]] = []
    for r0 in range(h):
        for c0 in range(w):
            if not mask[r0, c0] or visited[r0, c0]:
                continue
            q: deque[tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            r_min = r_max = r0
            c_min = c_max = c0
            peak_z = float(zmap[r0, c0])
            while q:
                r, c = q.popleft()
                r_min, r_max = min(r_min, r), max(r_max, r)
                c_min, c_max = min(c_min, c), max(c_max, c)
                peak_z = max(peak_z, float(zmap[r, c]))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            box = (
                max(0.0, c_min / float(w)),
                max(0.0, r_min / float(h)),
                min(1.0, (c_max + 1) / float(w)),
                min(1.0, (r_max + 1) / float(h)),
            )
            comps.append((peak_z, box))

    comps.sort(key=lambda item: item[0], reverse=True)
    return [
        CandidateRegion(bbox=box, score=float(score), query=query, source=source, img_idx=img_idx)
        for score, box in comps[:max_boxes]
    ]


class SaliencyExpert:
    """Cached multi-backend saliency proposer with Grounding DINO + SigLIP-2 fallback."""

    _MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}

    def __init__(self, cfg: SavpConfig, *, device: str | None = None) -> None:
        self.cfg = cfg
        self._requested_device = device or cfg.saliency_device

    def _resolve_device(self) -> str:
        if self._requested_device != "auto":
            return self._requested_device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"

    def _load_gdino(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        dev = self._resolve_device()
        model_ref = resolve_local_or_hf_model(self.cfg.gdino_model)
        key = (f"gdino::{model_ref}", dev)
        if key not in self._MODEL_CACHE:
            proc = AutoProcessor.from_pretrained(model_ref)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(model_ref)
            model.to(dev)
            if dev.startswith("cuda"):
                # Keep fp32 for small ~170M GDINO to avoid deformable-attn dtype quirks.
                model.float()
            model.eval()
            self._MODEL_CACHE[key] = (proc, model)
        proc, model = self._MODEL_CACHE[key]
        return proc, model, dev

    def _load_siglip(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModel, AutoProcessor

        dev = self._resolve_device()
        model_ref = resolve_local_or_hf_model(self.cfg.siglip_model)
        key = (f"siglip::{model_ref}", dev)
        if key not in self._MODEL_CACHE:
            proc = AutoProcessor.from_pretrained(model_ref)
            dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            model = AutoModel.from_pretrained(model_ref, dtype=dtype)
            model.to(dev)
            model.eval()
            self._MODEL_CACHE[key] = (proc, model)
        proc, model = self._MODEL_CACHE[key]
        return proc, model, dev

    def _detect_gdino(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        box_threshold: float,
        img_idx: int = 0,
    ) -> list[CandidateRegion]:
        import torch

        if not phrases:
            return []
        proc, model, dev = self._load_gdino()
        rgb = image.convert("RGB")
        w, h = rgb.size
        text_prompt = " . ".join(p.strip().rstrip(".") for p in phrases if p.strip()) + " ."
        inputs = proc(images=rgb, text=text_prompt, return_tensors="pt")
        inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)

        fn = proc.post_process_grounded_object_detection
        sig_params = set(inspect.signature(fn).parameters)
        kwargs: dict[str, Any] = {
            "outputs": outputs,
            "input_ids": inputs["input_ids"],
            "text_threshold": float(self.cfg.text_threshold),
            "target_sizes": [(h, w)],
        }
        if "threshold" in sig_params:
            kwargs["threshold"] = float(box_threshold)
        elif "box_threshold" in sig_params:
            kwargs["box_threshold"] = float(box_threshold)
        results = fn(**kwargs)
        res = results[0] if results else {}
        boxes = res.get("boxes", [])
        scores = res.get("scores", [])
        labels = res.get("text_labels", res.get("labels", []))

        out: list[CandidateRegion] = []
        for idx in range(len(boxes)):
            b = boxes[idx].tolist() if hasattr(boxes[idx], "tolist") else list(boxes[idx])
            sc = float(scores[idx].item() if hasattr(scores[idx], "item") else scores[idx])
            lbl = str(labels[idx]) if idx < len(labels) else (phrases[0] if len(phrases) == 1 else "")
            norm_box = (
                max(0.0, min(1.0, float(b[0]) / max(1, w))),
                max(0.0, min(1.0, float(b[1]) / max(1, h))),
                max(0.0, min(1.0, float(b[2]) / max(1, w))),
                max(0.0, min(1.0, float(b[3]) / max(1, h))),
            )
            if norm_box[2] > norm_box[0] and norm_box[3] > norm_box[1]:
                out.append(
                    CandidateRegion(
                        bbox=norm_box,
                        score=sc,
                        query=lbl,
                        source="gdino",
                        img_idx=img_idx,
                    )
                )
        out.sort(key=lambda c: c.score, reverse=True)
        return out

    @staticmethod
    def tile_boxes(w: int, h: int) -> list[tuple[int, int, int, int]]:
        """Global view plus four coarse and nine fine tiles with overlap."""
        specs: list[tuple[int, int, int, int]] = [(0, 0, w, h)]
        for grid_n in (2, 3):
            for r in range(grid_n):
                for c in range(grid_n):
                    # Slight 15% overlap between tiles to prevent boundary blind spots.
                    x0 = max(0, int((c / grid_n - 0.08) * w))
                    y0 = max(0, int((r / grid_n - 0.08) * h))
                    x1 = min(w, int(((c + 1) / grid_n + 0.08) * w))
                    y1 = min(h, int(((r + 1) / grid_n + 0.08) * h))
                    specs.append((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))

        return specs

    def similarities(self, images: list[Image.Image], queries: list[str]) -> np.ndarray:
        """One SigLIP batch, returning cosine similarity for every image/text pair."""
        import torch

        proc, model, dev = self._load_siglip()
        text_in = proc(text=queries, truncation=True, padding="max_length", return_tensors="pt")
        img_in = proc(images=images, return_tensors="pt")
        text_in = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in text_in.items()}
        img_in = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in img_in.items()}

        with torch.no_grad():
            txt_feat = model.get_text_features(**text_in)
            img_feat = model.get_image_features(**img_in)
            if hasattr(txt_feat, "pooler_output"):
                txt_feat = txt_feat.pooler_output
            if hasattr(img_feat, "pooler_output"):
                img_feat = img_feat.pooler_output
            txt_feat = txt_feat.float()
            img_feat = img_feat.float()
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return (img_feat @ txt_feat.T).cpu().numpy()

    def _compute_siglip_heatmap(self, image: Image.Image, query_text: str) -> np.ndarray:
        w, h = image.size
        specs = self.tile_boxes(w, h)
        tiles = [image.crop(box) for box in specs]
        sims = self.similarities(tiles, [query_text or "main object"])[:, 0]
        return self.tile_heatmap(w, h, specs, sims)

    @staticmethod
    def tile_heatmap(w, h, specs, sims) -> np.ndarray:
        # Accumulate differential similarity (tile_sim - global_sim) on a 12x12 spatial grid.
        gh, gw = 12, 12
        accum = np.zeros((gh, gw), dtype=np.float32)
        weights = np.zeros((gh, gw), dtype=np.float32)
        base_sim = float(sims[0])
        for idx in range(1, len(specs)):
            x0, y0, x1, y1 = specs[idx]
            gx0 = max(0, min(gw - 1, int(np.floor(x0 / max(1, w) * gw))))
            gy0 = max(0, min(gh - 1, int(np.floor(y0 / max(1, h) * gh))))
            gx1 = max(gx0 + 1, min(gw, int(np.ceil(x1 / max(1, w) * gw))))
            gy1 = max(gy0 + 1, min(gh, int(np.ceil(y1 / max(1, h) * gh))))
            delta = max(0.0, float(sims[idx]) - base_sim + 0.05)
            accum[gy0:gy1, gx0:gx1] += delta
            weights[gy0:gy1, gx0:gx1] += 1.0

        grid = accum / np.maximum(weights, 1.0)
        gmin, gmax = float(grid.min()), float(grid.max())
        if gmax > gmin + 1e-6:
            grid = (grid - gmin) / (gmax - gmin)
        return grid.astype(np.float32)

    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        *,
        backend: str | None = None,
        threshold_free_top1: bool | None = None,
        self_attn_fn: Any = None,
        question_fallback: str = "",
        seed: int = 0,
        img_idx: int = 0,
        need_heatmap: bool = False,
    ) -> SaliencyOutput:
        """Run saliency detection under the active H3/stage backend."""
        t0 = time.perf_counter()
        mode = backend or self.cfg.saliency_backend
        top1_nogate = self.cfg.threshold_free_top1 if threshold_free_top1 is None else bool(threshold_free_top1)
        if not phrases and mode not in ("none", "random", "grid"):
            # A full question would reintroduce MCQ choices and answer instructions.
            return SaliencyOutput(candidates=[], heatmap=None, latency_ms=0.0, backend_used=mode)
        query_joined = ", ".join(phrases) or "key object"

        def compute() -> SaliencyOutput:
            return self._detect_uncached(image, phrases, mode, top1_nogate, img_idx, self_attn_fn,
                                         seed, need_heatmap, query_joined)

        location = self.cfg.saliency_cache_dir
        if not location or mode not in {"gdino_only", "gdino_siglip", "siglip_only"}:
            return compute()

        cfg = self.cfg
        key = [1, image.size, image.mode, phrases, mode, top1_nogate, img_idx, need_heatmap,
               cfg.gdino_model, cfg.siglip_model, cfg.box_threshold, cfg.text_threshold,
               cfg.min_area_ratio, cfg.max_area_ratio, cfg.siglip_z_threshold, self._resolve_device()]
        digest = hashlib.sha256(json.dumps(key).encode())
        for y in range(0, image.height, 256):
            digest.update(image.crop((0, y, image.width, min(image.height, y + 256))).tobytes())
        folder = Path(location)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (digest.hexdigest() + ".json")
        if path.exists():
            try:
                saved = json.loads(path.read_text())
                candidates = [CandidateRegion(**{**row, "bbox": tuple(row["bbox"])})
                              for row in saved["candidates"]]
                heatmap = saved["heatmap"]
                return SaliencyOutput(candidates, None if heatmap is None else np.asarray(heatmap, np.float32),
                                      (time.perf_counter() - t0) * 1000, mode, cache_hit=True)
            except (KeyError, TypeError, ValueError):
                pass  # Rebuild a damaged entry from the source image.
        out = compute()
        with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as f:
            json.dump({"candidates": [asdict(c) for c in out.candidates],
                       "heatmap": None if out.heatmap is None else out.heatmap.tolist()}, f)
        Path(f.name).replace(path)
        return out

    def _detect_uncached(self, image, phrases, mode, top1_nogate, img_idx, self_attn_fn,
                         seed, need_heatmap, query_joined):
        t0 = time.perf_counter()
        if mode == "none":
            return SaliencyOutput(candidates=[], heatmap=None, latency_ms=0.0, backend_used=mode)

        if mode == "grid":
            # Deterministic 4-quadrant + center boxes for H3 multi-crop control.
            grid_boxes = [
                (0.05, 0.05, 0.50, 0.50),
                (0.50, 0.05, 0.95, 0.50),
                (0.05, 0.50, 0.50, 0.95),
                (0.25, 0.25, 0.75, 0.75),
            ]
            cands = [
                CandidateRegion(bbox=b, score=1.0, query=query_joined, source="grid", img_idx=img_idx)
                for b in grid_boxes
            ]
            dt = (time.perf_counter() - t0) * 1000.0
            return SaliencyOutput(candidates=cands, heatmap=None, latency_ms=dt, backend_used=mode)

        if mode == "random":
            rng = random.Random(seed)
            cands: list[CandidateRegion] = []
            for _ in range(3):
                bw = rng.uniform(0.25, 0.45)
                bh = rng.uniform(0.25, 0.45)
                x1 = rng.uniform(0.02, 0.96 - bw)
                y1 = rng.uniform(0.02, 0.96 - bh)
                cands.append(
                    CandidateRegion(
                        bbox=(round(x1, 4), round(y1, 4), round(x1 + bw, 4), round(y1 + bh, 4)),
                        score=1.0,
                        query=query_joined,
                        source="random",
                        img_idx=img_idx,
                    )
                )
            dt = (time.perf_counter() - t0) * 1000.0
            return SaliencyOutput(candidates=cands, heatmap=None, latency_ms=dt, backend_used=mode)

        if mode == "self_attn":
            if self_attn_fn is None:
                raise RuntimeError("saliency_backend='self_attn' requires self_attn_fn callback")
            smap, _ = self_attn_fn(image, query_joined)
            cands = _connected_peak_boxes(
                smap,
                z_threshold=self.cfg.siglip_z_threshold,
                query=query_joined,
                source="self_attn",
                img_idx=img_idx,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            return SaliencyOutput(candidates=cands, heatmap=smap, latency_ms=dt, backend_used=mode)

        if mode == "siglip_only":
            smap = self._compute_siglip_heatmap(image, query_joined)
            cands = _connected_peak_boxes(
                smap,
                z_threshold=self.cfg.siglip_z_threshold,
                query=query_joined,
                source="siglip",
                img_idx=img_idx,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            return SaliencyOutput(candidates=cands, heatmap=smap, latency_ms=dt, backend_used=mode)

        if mode in ("gdino_only", "gdino_siglip"):
            box_thr = 0.05 if top1_nogate else self.cfg.box_threshold
            gd_cands = self._detect_gdino(image, phrases, box_threshold=box_thr, img_idx=img_idx)
            if top1_nogate and gd_cands:
                gd_cands = gd_cands[:1]

            valid_gd = [
                c
                for c in gd_cands
                if self.cfg.min_area_ratio <= c.area_ratio <= self.cfg.max_area_ratio
            ]
            smap: np.ndarray | None = None
            if mode == "gdino_siglip" and (not valid_gd or need_heatmap):
                smap = self._compute_siglip_heatmap(image, query_joined)
                if not valid_gd:
                    sig_cands = _connected_peak_boxes(
                        smap,
                        z_threshold=self.cfg.siglip_z_threshold,
                        query=query_joined,
                        source="siglip",
                        img_idx=img_idx,
                    )
                    gd_cands = sig_cands
            dt = (time.perf_counter() - t0) * 1000.0
            return SaliencyOutput(candidates=gd_cands, heatmap=smap, latency_ms=dt, backend_used=mode)

        raise ValueError(f"unknown saliency_backend: {mode!r}")


# --------------------------------------------------------------------------- Stage-0 Sanity Runner

def _draw_saliency_preview(
    image: Image.Image,
    candidates: list[CandidateRegion],
    admitted: list[CandidateRegion],
    padding_ratio: float,
) -> Image.Image:
    rgb = image.convert("RGB").copy()
    w, h = rgb.size
    max_side = 1280
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        w, h = rgb.size

    draw = ImageDraw.Draw(rgb)
    admitted_boxes = {c.bbox for c in admitted}
    for cand in candidates:
        x1, y1, x2, y2 = cand.bbox
        is_adm = cand.bbox in admitted_boxes
        color = (30, 210, 60) if is_adm else (230, 140, 40)
        draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=color, width=3 if is_adm else 2)
        if is_adm and padding_ratio > 0:
            pw = (x2 - x1) * padding_ratio
            ph = (y2 - y1) * padding_ratio
            px1 = max(0.0, x1 - pw) * w
            py1 = max(0.0, y1 - ph) * h
            px2 = min(1.0, x2 + pw) * w
            py2 = min(1.0, y2 + ph) * h
            draw.rectangle([px1, py1, px2, py2], outline=(50, 170, 255), width=2)
        label = f"{cand.source}:{cand.score:.2f} {cand.query[:24]}"
        draw.text((max(2, x1 * w + 3), max(2, y1 * h + 3)), label, fill=color)
    return rgb


def run_saliency_sanity_check(
    samples: list[Any],
    cfg: SavpConfig,
    output_dir: Path,
    *,
    max_previews: int = 24,
) -> dict[str, Any]:
    """Stage 0 standalone test: run external saliency + WriteGate without loading Qwen3-VL."""
    from .calibration import extract_visual_subqueries
    from .pool import StructuredVisualPool

    output_dir = Path(output_dir)
    preview_dir = output_dir / "saliency_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    expert = SaliencyExpert(cfg)
    latencies: list[float] = []
    raw_counts: list[int] = []
    admitted_counts: list[int] = []
    area_ratios: list[float] = []
    sources: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    from ..diagnostics.datasets import materialize_samples

    for idx, sample in enumerate(materialize_samples(samples)):
        phrases = extract_visual_subqueries("", sample.question, is_pre_cot=True, max_phrases=3)
        out = expert.detect(
            sample.image,
            phrases,
            question_fallback=sample.question,
            seed=idx,
            need_heatmap=False,
        )
        pool = StructuredVisualPool(sample.image, max_slots=cfg.max_slots)
        admitted: list[CandidateRegion] = []
        rejects: list[str] = []
        for cand in out.candidates:
            ok, reason, _slot = pool.try_admit(cand, step=0, cfg=cfg)
            if ok:
                admitted.append(cand)
                area_ratios.append(cand.area_ratio)
                sources[cand.source] = sources.get(cand.source, 0) + 1
            else:
                rejects.append(reason)

        latencies.append(out.latency_ms)
        raw_counts.append(len(out.candidates))
        admitted_counts.append(len(admitted))
        records.append({
            "id": sample.id,
            "benchmark": sample.benchmark,
            "phrases": phrases,
            "raw_candidates": len(out.candidates),
            "admitted_slots": len(admitted),
            "reject_reasons": rejects,
            "latency_ms": round(out.latency_ms, 2),
            "cache_hit": out.cache_hit,
        })
        if idx < max_previews:
            vis = _draw_saliency_preview(sample.image, out.candidates, admitted, cfg.crop_padding_ratio)
            vis.save(preview_dir / f"{idx:03d}_{sample.id.replace('/', '_')}.png")

    hit_rate = float(np.mean([c > 0 for c in admitted_counts])) * 100.0 if admitted_counts else 0.0
    report = {
        "n_samples": len(samples),
        "backend": cfg.saliency_backend,
        "admit_hit_rate_pct": round(hit_rate, 2),
        "mean_raw_candidates": round(float(np.mean(raw_counts)), 3) if raw_counts else 0.0,
        "mean_admitted_slots": round(float(np.mean(admitted_counts)), 3) if admitted_counts else 0.0,
        "mean_admitted_area_ratio": round(float(np.mean(area_ratios)), 4) if area_ratios else 0.0,
        "latency_ms_p50": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "admitted_sources": sources,
        "samples": records,
    }
    (output_dir / "saliency_check_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# Stage 0 Saliency & WriteGate Sanity Report",
        "",
        f"- Samples: `{report['n_samples']}` | Backend: `{report['backend']}`",
        f"- Admit hit rate: `{report['admit_hit_rate_pct']}%`",
        f"- Mean raw candidates -> admitted slots: `{report['mean_raw_candidates']}` -> `{report['mean_admitted_slots']}`",
        f"- Mean admitted bbox area ratio: `{report['mean_admitted_area_ratio']}`",
        f"- Latency p50 / p95: `{report['latency_ms_p50']} ms` / `{report['latency_ms_p95']} ms`",
        f"- Admitted sources: `{sources}`",
        f"- Visual overlays saved under: `{preview_dir}`",
    ]
    (output_dir / "saliency_check_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
