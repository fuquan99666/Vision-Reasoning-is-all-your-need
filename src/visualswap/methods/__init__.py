"""Experiment methods, loaded lazily by name.

``available()`` and the CLI ``list`` command work without importing torch/vLLM;
only the selected module is imported on ``get_method``.
"""

from __future__ import annotations

import importlib

from ..utils.registry import METHODS

METHOD_MODULES = {
    "visualswap": "visualswap",
    "context_ablation": "context_ablation",
    "attention_probe": "attention_probe",
    "reimage": "reimage",
    "attention_floor": "attention_floor",
    "attention_amplify": "attention_amplify",
}

METHOD_DESCRIPTIONS = {
    "visualswap": "Main protocol exp1-4 over vLLM (base / swapped / probe / multi-turn).",
    "context_ablation": "Probe with 0/25/50/75/100% of R_a retained.",
    "attention_probe": "Teacher-forced image-attention trace (baseline/probe/multi-turn/context).",
    "reimage": "Re-append I_b before/after P or in a new user turn; capture both spans.",
    "attention_floor": "Per-head dynamic image-attention floor during probe decoding.",
    "attention_amplify": "Multiply image attention by alpha during probe decoding.",
}


def available() -> list[str]:
    return sorted(set(METHOD_MODULES) | set(METHODS.names()))


def get_method(name: str):
    if name in METHOD_MODULES:
        importlib.import_module(f"{__name__}.{METHOD_MODULES[name]}")
    return METHODS.get(name)()
