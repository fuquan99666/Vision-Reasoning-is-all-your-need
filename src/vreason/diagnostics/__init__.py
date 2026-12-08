"""Diagnostic experiments suite for Qwen3-VL-8B-Thinking.

Provides standalone single-turn visual reasoning diagnostics covering:
  - Input perturbations: no-image, equal-resolution Gaussian noise,
    random patch occlusion, and salient-region occlusion (self-attention / edge).
  - Input visual repetition: repeating the input image 1/2/3/5 times.
  - Periodic mid-CoT injection: reflection text, cached vision embeddings
    (with 3D MRoPE & DeepStack), vision+text combo, and matched random controls
    (Gaussian continuous embeddings / random vocabulary tokens).
  - Unified multi-depth (shallow/mid/deep) region-wise & 2D spatial attention
    tracing, automated statistical summary, and matplotlib visualization.

Heavy ML libraries (torch/transformers) stay lazy inside runtime methods so
CLI listing, config validation, summary tables, and CPU tests stay fast.
"""

from __future__ import annotations

from .config import DiagConfig

__all__ = ["DiagConfig"]
