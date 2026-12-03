"""Dataset factory for VisualSwap subsets."""

from __future__ import annotations

from .visualswap import VisualSwapDataset


def build_visualswap_dataset(
    subset: str, max_samples: int | None = None, data_dir: str | None = None
) -> VisualSwapDataset:
    return VisualSwapDataset(subset, max_samples=max_samples, data_dir=data_dir)
