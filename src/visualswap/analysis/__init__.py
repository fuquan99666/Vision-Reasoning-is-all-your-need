"""Analysis functions, loaded lazily by name."""

from __future__ import annotations

import importlib

ANALYSIS_MODULES = {
    "visualswap": "summarize_visualswap",
}


def available() -> list[str]:
    return sorted(ANALYSIS_MODULES)


def get_analysis(name: str):
    if name not in ANALYSIS_MODULES:
        raise KeyError(f"unknown analysis {name!r}; available: {', '.join(available())}")
    return importlib.import_module(f"{__name__}.{ANALYSIS_MODULES[name]}").run
