"""Experiment plugins: dataset protocol, prompts, scoring and analysis.

Each plugin registers the configuration and runnable pieces it owns. The
built-in VisualSwap plugin is loaded below so its sections exist as soon as
``vreason`` is imported.
"""

from __future__ import annotations

import importlib

from ..core.registry import ANALYSES
from ..diagnostics import config as _diag_config  # noqa: F401
from ..naive import config as _naive_config  # noqa: F401
from ..savp import config as _savp_config  # noqa: F401
from .visualswap import config as _visualswap_config  # noqa: F401

ANALYSIS_MODULES = {
    "visualswap": "vreason.plugins.visualswap.analysis",
    "diag": "vreason.diagnostics.analysis",
    "savp": "vreason.savp.analysis",
}


def available() -> list[str]:
    return sorted(set(ANALYSIS_MODULES) | set(ANALYSES.names()))


def get_analysis(name: str):
    if name in ANALYSES:
        return ANALYSES.get(name)
    module = ANALYSIS_MODULES.get(name)
    if module is None:
        raise KeyError(
            f"unknown analysis {name!r}; available: {', '.join(available())}"
        )
    importlib.import_module(module)
    return ANALYSES.get(name)
