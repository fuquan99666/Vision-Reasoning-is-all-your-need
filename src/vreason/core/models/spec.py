"""Qwen3-VL specifics resolved from the typed experiment config.

Both supported checkpoints — Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking —
share the defaults; they differ only in how they are prompted/evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...config import ExperimentConfig, ModelConfig

_DEFAULT_MODEL = ModelConfig()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    image_token_id: int = _DEFAULT_MODEL.image_token_id
    think_end: str = _DEFAULT_MODEL.think_end
    trace_layers: tuple[int, ...] = _DEFAULT_MODEL.trace_layers


def spec_for(model_path: str | Path, cfg: ExperimentConfig | None = None) -> ModelSpec:
    model = cfg.model if cfg is not None else _DEFAULT_MODEL
    return ModelSpec(
        name=Path(model_path).name,
        image_token_id=model.image_token_id,
        think_end=model.think_end,
        trace_layers=model.trace_layers,
    )
