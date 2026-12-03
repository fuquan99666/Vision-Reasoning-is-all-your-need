"""Dataset helpers.

The parquet-backed dataset classes are imported lazily so that prompt-only
code paths (and the CLI catalogue) work without pandas / pyarrow installed.
Saved-generation records are validated eagerly by :mod:`visualswap.data.records`.
"""

from .base import Segment, clean, is_nan, maybe_list, pil_from, segments_to_content
from .records import (
    RecordValidationError,
    StageRecord,
    load_records,
    load_stage_records,
    select_samples,
)

_LAZY = {
    "VisualSwapDataset": (".visualswap", "VisualSwapDataset"),
    "build_visualswap_dataset": (".registry", "build_visualswap_dataset"),
}


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(name)
    module, attr = _LAZY[name]
    from importlib import import_module

    return getattr(import_module(module, __name__), attr)


__all__ = [
    "RecordValidationError",
    "Segment",
    "StageRecord",
    "VisualSwapDataset",
    "build_visualswap_dataset",
    "clean",
    "is_nan",
    "load_records",
    "load_stage_records",
    "maybe_list",
    "pil_from",
    "segments_to_content",
    "select_samples",
]
