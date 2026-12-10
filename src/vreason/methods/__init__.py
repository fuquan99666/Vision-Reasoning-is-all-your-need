"""Experiment methods, loaded lazily by name.

``available()`` and the CLI ``list`` command work without importing torch/vLLM;
only the selected module is imported on ``get_method``.
"""

from __future__ import annotations

import importlib

from ..core.registry import METHODS
from . import config as _config  # noqa: F401  (registers method sections)

METHOD_MODULES = {
    "visualswap": "vreason.plugins.visualswap.protocol",
    "context_ablation": "vreason.methods.context_ablation",
    "attention_probe": "vreason.methods.attention_probe",
    "reimage": "vreason.methods.reimage",
    "attention_floor": "vreason.methods.attention_floor",
    "attention_amplify": "vreason.methods.attention_amplify",
    "diag_perturb": "vreason.diagnostics.methods",
    "diag_repeat": "vreason.diagnostics.methods",
    "diag_inject": "vreason.diagnostics.methods",
    "naive_prompt": "vreason.naive.methods",
    "naive_head_floor": "vreason.naive.methods",
    "naive_cot_window": "vreason.naive.methods",
    "naive_mrope": "vreason.naive.methods",
    "naive_vcd": "vreason.naive.methods",
    "savp_cot": "vreason.savp.methods",
    "savp_calib": "vreason.savp.methods",
}

METHOD_DESCRIPTIONS = {
    "visualswap": "Main protocol exp1-4 over vLLM (base / swapped / probe / multi-turn).",
    "context_ablation": "Probe with 0/25/50/75/100% of R_a retained.",
    "attention_probe": "Teacher-forced image-attention trace (baseline/probe/multi-turn/context).",
    "reimage": "Re-append I_b before/after P or in a new user turn; capture both spans.",
    "attention_floor": "Per-head dynamic image-attention floor during probe decoding.",
    "attention_amplify": "Multiply image attention by alpha during probe decoding.",
    "diag_perturb": "Diagnostics Exp 2-3: clean / no-image / Gaussian noise / random & saliency occlusion.",
    "diag_repeat": "Diagnostics Exp 4: repeat input image 1/2/3/5x with multi-depth attention trace.",
    "diag_inject": "Diagnostics Exp 5-8: periodic text / vision / combo / random-token injection.",
    "naive_prompt": "Naive M1: Query-Before-Image input order + Visual-First <think> prefill.",
    "naive_head_floor": "Naive M2: Sink-immune visual-head relative floor (causal_delta / value_norm).",
    "naive_cot_window": "Naive M3: StreamingLLM Pre-RoPE hard CoT window (256/512/784) & soft -1 bias.",
    "naive_mrope": "Naive M4: MRoPE 4A fractional step (all/T-only 0.25) & 4B in-place Key refresh (N=256).",
    "naive_vcd": "Naive M5: Shared-KV image-masked Visual Contrastive Decoding (alpha=0.5, beta=0.1).",
    "savp_cot": "SAVP-CoT: Saliency-Anchored Visual Pool + adaptive early-stop/reset + 3D M-RoPE + APCD.",
    "savp_calib": "SAVP Stage-0: Standalone saliency sanity check & H1 Youden ROC threshold calibration.",
}


def available() -> list[str]:
    return sorted(set(METHOD_MODULES) | set(METHODS.names()))


def get_method(name: str):
    if name in METHODS:
        return METHODS.get(name)()
    module = METHOD_MODULES.get(name)
    if module is None:
        raise KeyError(
            f"unknown method {name!r}; available: {', '.join(available())}")
    importlib.import_module(module)
    return METHODS.get(name)()
