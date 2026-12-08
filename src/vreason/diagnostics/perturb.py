"""Image perturbations, Gaussian noise, and saliency-guided occlusion (Exp 2 & 3).

Supports:
  - ``clean``                : untouched original RGB image
  - ``no_image``             : text-only (no visual input)
  - ``gaussian_noise``       : equal-resolution RGB Gaussian noise image
  - ``random_mask_<pct>``    : random grid-patch occlusion of ``<pct>%`` area
  - ``saliency_mask_<pct>``  : occlude top ``<pct>%`` highest-saliency patches
  - ``low_saliency_mask_<pct>`` : control — occlude bottom ``<pct>%`` patches

Custom external saliency models (e.g., DINOv2, CLIPSeg) can be plugged in
via :func:`register_saliency_provider` without touching core code.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from PIL import Image

SaliencyProvider = Callable[[Image.Image, str, int, int], np.ndarray]
_SALIENCY_PROVIDERS: dict[str, SaliencyProvider] = {}

_MASK_COND_RE = re.compile(r"^(random|saliency|low_saliency)_mask_(\d{1,2})$")


def register_saliency_provider(name: str, fn: SaliencyProvider) -> None:
    """Register an external saliency map provider ``fn(image, question, grid_h, grid_w) -> (grid_h, grid_w)``."""
    _SALIENCY_PROVIDERS[name] = fn


def get_saliency_provider(name: str) -> SaliencyProvider | None:
    return _SALIENCY_PROVIDERS.get(name)


def parse_perturb_condition(condition: str) -> dict[str, Any]:
    """Parse a perturbation condition name into structured parameters."""
    if condition in ("clean", "no_image", "gaussian_noise"):
        return {"kind": condition, "ratio": 0.0}
    m = _MASK_COND_RE.match(condition)
    if not m:
        raise ValueError(
            f"unknown perturb condition {condition!r}; expected clean, no_image, "
            "gaussian_noise, or (random|saliency|low_saliency)_mask_<1-99>"
        )
    mode_map = {
        "random": "random",
        "saliency": "top_salient",
        "low_saliency": "bottom_salient",
    }
    pct = int(m.group(2))
    if not (1 <= pct <= 99):
        raise ValueError(f"mask percentage must be in 1..99, got {pct}")
    return {"kind": "mask", "mode": mode_map[m.group(1)], "ratio": pct / 100.0}


def make_gaussian_noise_image(
    image: Image.Image,
    seed: int = 42,
    mode: Literal["standard", "matched"] = "standard",
) -> Image.Image:
    """Create an equal-resolution RGB Gaussian noise image."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, c = arr.shape
    rng = np.random.default_rng(seed)
    if mode == "matched":
        mean = arr.mean(axis=(0, 1), keepdims=True)
        std = np.maximum(arr.std(axis=(0, 1), keepdims=True), 15.0)
        noise = rng.normal(loc=mean, scale=std, size=(h, w, c))
    else:
        noise = rng.normal(loc=127.5, scale=50.0, size=(h, w, c))
    clipped = np.clip(np.rint(noise), 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def compute_edge_saliency_map(
    image: Image.Image,
    grid_h: int = 14,
    grid_w: int = 14,
) -> np.ndarray:
    """Compute a zero-dependency visual saliency grid using gradient energy + local variance.

    Especially effective on math diagrams, charts, and documents (high ink/edge density).
    Returns a float32 array of shape ``(grid_h, grid_w)`` normalized to ``[0, 1]``.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.ones((grid_h, grid_w), dtype=np.float32)

    # Pure-NumPy Sobel gradient magnitude
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    energy = np.zeros_like(gray)
    energy[1:-1, 1:-1] = mag

    # Add distance from background median to capture solid colored objects / markers.
    bg = float(np.median(gray))
    contrast = np.abs(gray - bg)
    combined = 0.7 * energy + 0.3 * contrast

    grid = np.zeros((grid_h, grid_w), dtype=np.float32)
    ys = np.linspace(0, h, grid_h + 1, dtype=int)
    xs = np.linspace(0, w, grid_w + 1, dtype=int)
    for r in range(grid_h):
        y0, y1 = int(ys[r]), max(int(ys[r + 1]), int(ys[r]) + 1)
        for c in range(grid_w):
            x0, x1 = int(xs[c]), max(int(xs[c + 1]), int(xs[c]) + 1)
            patch = combined[y0:min(y1, h), x0:min(x1, w)]
            grid[r, c] = float(patch.mean()) if patch.size else 0.0

    gmin, gmax = float(grid.min()), float(grid.max())
    if gmax > gmin + 1e-8:
        grid = (grid - gmin) / (gmax - gmin)
    return grid


def mask_image_by_grid(
    image: Image.Image,
    saliency_grid: np.ndarray | None,
    ratio: float,
    mode: Literal["random", "top_salient", "bottom_salient"] = "random",
    fill: Literal["mean", "zero", "gaussian"] = "mean",
    seed: int = 42,
    fallback_grid: tuple[int, int] = (14, 14),
) -> tuple[Image.Image, np.ndarray]:
    """Occlude a ``ratio`` fraction of grid patches in pixel space.

    When ``saliency_grid`` is provided (e.g., Qwen3-VL ViT merged patch grid
    ``(H_m, W_m)``), all three modes (``random``, ``top_salient``, ``bottom_salient``)
    share the exact same grid resolution and masked cell count for fair comparison.

    Returns ``(occluded_rgb_image, boolean_mask_grid)`` where ``True`` means occluded.
    """
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    h, w, _ = arr.shape

    if saliency_grid is not None:
        scores = np.asarray(saliency_grid, dtype=np.float32)
        if scores.ndim != 2:
            raise ValueError(f"saliency_grid must be 2D, got shape {scores.shape}")
        grid_h, grid_w = scores.shape
    else:
        grid_h, grid_w = fallback_grid
        scores = None

    total = grid_h * grid_w
    if ratio <= 0.0:
        return rgb.copy(), np.zeros((grid_h, grid_w), dtype=bool)
    if ratio >= 1.0:
        k = total
    else:
        k = max(1, min(total - 1, round(total * ratio)))

    rng = np.random.default_rng(seed)
    mask_flat = np.zeros(total, dtype=bool)
    if mode == "random":
        chosen = rng.choice(total, size=k, replace=False)
        mask_flat[chosen] = True
    else:
        if scores is None:
            scores = compute_edge_saliency_map(rgb, grid_h, grid_w)
        flat_scores = scores.reshape(-1)
        # Tiny deterministic jitter breaks exact ties cleanly without changing strict order.
        jitter = rng.uniform(0.0, 1e-7, size=total)
        order = np.argsort(flat_scores + jitter)
        chosen = order[-k:] if mode == "top_salient" else order[:k]
        mask_flat[chosen] = True

    mask_grid = mask_flat.reshape(grid_h, grid_w)

    if fill == "mean":
        fill_color = np.rint(arr.mean(axis=(0, 1))).astype(np.uint8)
    elif fill == "zero":
        fill_color = np.zeros(3, dtype=np.uint8)
    else:
        fill_color = None

    ys = np.linspace(0, h, grid_h + 1, dtype=int)
    xs = np.linspace(0, w, grid_w + 1, dtype=int)
    for r in range(grid_h):
        y0, y1 = int(ys[r]), int(ys[r + 1])
        if y1 <= y0:
            continue
        for c in range(grid_w):
            if not mask_grid[r, c]:
                continue
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if x1 <= x0:
                continue
            if fill == "gaussian":
                patch_noise = rng.normal(127.5, 50.0, size=(y1 - y0, x1 - x0, 3))
                arr[y0:y1, x0:x1] = np.clip(np.rint(patch_noise), 0, 255).astype(np.uint8)
            else:
                arr[y0:y1, x0:x1] = fill_color

    return Image.fromarray(arr, mode="RGB"), mask_grid


register_saliency_provider("edge", lambda img, q, gh, gw: compute_edge_saliency_map(img, gh, gw))
