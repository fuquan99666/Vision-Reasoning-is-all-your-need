"""Project-relative path resolution.

The repository layout is::

    <root>/models, <root>/data, <root>/results, <root>/logs

Set ``VREASON_ROOT`` to relocate the artifact root without editing code.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("VREASON_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"


def resolve(path: str | os.PathLike[str] | None) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    if path is None:
        raise ValueError("path is required")
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def model_path(name_or_path: str) -> Path:
    """Resolve a model directory name against ``models/``."""
    p = Path(name_or_path)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return MODELS_DIR / p


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
