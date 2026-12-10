"""Typed configuration section and condition parsers for the five naive methods."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..config import ConfigError, register_section

VALID_PROMPT_CONDITIONS = frozenset({
    "baseline",
    "q_before_img",
    "visual_prefill",
    "q_before_img_prefill",
})

VALID_HEAD_FLOOR_CONDITIONS = frozenset({
    "baseline",
    "causal_delta",
    "value_norm",
    "raw_mass",
})

VALID_VCD_CONDITIONS = frozenset({
    "baseline",
    "vcd_always",
    "vcd_answer_only",
    "vcd_high_entropy",
})

_HARD_WIN_RE = re.compile(r"^hard_w(\d+)$")
_SOFT_WIN_RE = re.compile(r"^soft_w(\d+)(?:_b(\d+(?:p\d+)?|\d+\.\d+))?$")
_SCALE_ALL_RE = re.compile(r"^scale_all_(\d+(?:p\d+)?|\d+\.\d+)$")
_SCALE_T_RE = re.compile(r"^scale_t_(\d+(?:p\d+)?|\d+\.\d+)$")
_REFRESH_IMG_RE = re.compile(r"^refresh_img_(\d+)$")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _parse_encoded_float(token: str) -> float:
    """Decode compact condition floats: ``'025' -> 0.25``, ``'05' -> 0.5``, ``'1p5' -> 1.5``."""
    if "p" in token:
        return float(token.replace("p", "."))
    if "." in token:
        return float(token)
    if token.startswith("0") and len(token) > 1:
        return float("0." + token[1:])
    return float(token)


def parse_cot_window_condition(name: str, default_soft_bias: float = -1.0) -> dict[str, Any]:
    """Parse a Method 3 condition name into a normalized spec dictionary.

    Supported forms:
      - ``baseline``
      - ``hard_w<W>`` (e.g. ``hard_w256``, ``hard_w512``, ``hard_w784``)
      - ``soft_w<W>`` or ``soft_w<W>_b<B>`` (e.g. ``soft_w512_b1`` -> bias ``-1.0``)
    """
    if name == "baseline":
        return {"kind": "baseline", "window": None, "bias": 0.0}
    m = _HARD_WIN_RE.match(name)
    if m:
        w = int(m.group(1))
        _check(w > 0, f"naive.cot_window_conditions: window must be > 0 in {name!r}")
        return {"kind": "hard", "window": w, "bias": 0.0}
    m = _SOFT_WIN_RE.match(name)
    if m:
        w = int(m.group(1))
        _check(w > 0, f"naive.cot_window_conditions: window must be > 0 in {name!r}")
        if m.group(2) is not None:
            mag = _parse_encoded_float(m.group(2))
            bias = -abs(mag)
        else:
            bias = float(default_soft_bias)
        return {"kind": "soft", "window": w, "bias": bias}
    raise ConfigError(
        f"naive.cot_window_conditions: invalid condition {name!r}; expected 'baseline', "
        "'hard_w<N>' (e.g. hard_w256), or 'soft_w<N>_b<B>' (e.g. soft_w512_b1)"
    )


def parse_mrope_condition(name: str) -> dict[str, Any]:
    """Parse a Method 4 condition name into a normalized spec dictionary.

    Supported forms:
      - ``baseline``
      - ``scale_all_<delta>`` (e.g. ``scale_all_025`` -> delta=0.25 on T, H, W)
      - ``scale_t_<delta>``   (e.g. ``scale_t_025``   -> delta=0.25 on T only; H, W stay 1.0)
      - ``refresh_img_<N>``   (e.g. ``refresh_img_256`` -> in-place image Key shift every N steps)
    """
    if name == "baseline":
        return {"kind": "baseline"}
    m = _SCALE_ALL_RE.match(name)
    if m:
        delta = _parse_encoded_float(m.group(1))
        _check(0.0 < delta <= 1.0, f"naive.mrope_conditions: delta must be in (0, 1] in {name!r}")
        return {"kind": "scale_all", "delta": delta}
    m = _SCALE_T_RE.match(name)
    if m:
        delta = _parse_encoded_float(m.group(1))
        _check(0.0 < delta <= 1.0, f"naive.mrope_conditions: delta must be in (0, 1] in {name!r}")
        return {"kind": "scale_t", "delta": delta}
    m = _REFRESH_IMG_RE.match(name)
    if m:
        interval = int(m.group(1))
        _check(interval > 0, f"naive.mrope_conditions: interval must be > 0 in {name!r}")
        return {"kind": "refresh_img", "interval": interval}
    raise ConfigError(
        f"naive.mrope_conditions: invalid condition {name!r}; expected 'baseline', "
        "'scale_all_<delta>', 'scale_t_<delta>', or 'refresh_img_<N>'"
    )


@dataclass(frozen=True)
class NaiveConfig:
    """Configuration for ``naive_prompt``, ``naive_head_floor``, ``naive_cot_window``,
    ``naive_mrope``, and ``naive_vcd``.

    Every option can be overridden via JSON config or ``--set naive.<key>=<val>``.
    """

    # --- Method 1: Query-Before-Image + Visual-First Prefill ---------------
    prompt_conditions: tuple[str, ...] = (
        "baseline",
        "q_before_img",
        "visual_prefill",
        "q_before_img_prefill",
    )
    visual_first_system_prompt: str = (
        "Carefully inspect the image before reasoning. First list only the exact "
        "visual observations directly relevant to the question (positions, counts, "
        "text, colors, spatial relations) in 2-4 brief bullet points, then derive "
        "the final answer concisely without second-guessing your initial visual reading."
    )
    visual_prefill_text: str = "Key visual observations from the image:\n- "

    # --- Method 2: Sink-Immune Visual-Head Relative Floor ------------------
    head_floor_conditions: tuple[str, ...] = (
        "baseline",
        "causal_delta",
        "value_norm",
    )
    head_floor_reverse_input: bool = True
    head_top_ratio: float = 0.30
    head_relative_gamma: float = 0.50
    head_max_scale: float = 4.0
    head_calib_start_step: int = 4
    head_calib_steps: int = 8
    head_raw_calib_steps: int = 4
    head_floor_layers: tuple[int, ...] = tuple(range(8, 36))
    head_min_baseline_mass: float = 1e-4

    # --- Method 3: StreamingLLM Pre-RoPE Hard Window & Soft Logit Bias -----
    cot_window_conditions: tuple[str, ...] = (
        "baseline",
        "hard_w256",
        "hard_w512",
        "hard_w784",
        "soft_w512_b1",
    )
    cot_sink_tokens: int = 4
    cot_soft_bias: float = -1.0

    # --- Method 4: MRoPE Fractional Step (4A) & In-Place Key Refresh (4B) --
    mrope_conditions: tuple[str, ...] = (
        "baseline",
        "scale_all_025",
        "scale_t_025",
        "refresh_img_256",
    )
    mrope_scale_think_only: bool = True
    mrope_refresh_offset: int = 16
    mrope_refresh_on_think_end_if_none: bool = True
    mrope_max_refreshes: int = 16

    # --- Method 5: KV-Masked Visual Contrastive Decoding -------------------
    vcd_conditions: tuple[str, ...] = (
        "baseline",
        "vcd_always",
    )
    vcd_alpha: float = 0.5
    vcd_beta: float = 0.1
    vcd_lossless_skip: bool = True
    vcd_entropy_threshold: float = 0.5

    def __post_init__(self) -> None:
        # M1 validation
        _check(bool(self.prompt_conditions), "naive.prompt_conditions must not be empty")
        bad_p = sorted(set(self.prompt_conditions) - VALID_PROMPT_CONDITIONS)
        _check(
            not bad_p,
            f"naive.prompt_conditions has unknown condition(s): {', '.join(bad_p)}; "
            f"valid: {', '.join(sorted(VALID_PROMPT_CONDITIONS))}",
        )

        # M2 validation
        _check(bool(self.head_floor_conditions), "naive.head_floor_conditions must not be empty")
        bad_h = sorted(set(self.head_floor_conditions) - VALID_HEAD_FLOOR_CONDITIONS)
        _check(
            not bad_h,
            f"naive.head_floor_conditions has unknown condition(s): {', '.join(bad_h)}; "
            f"valid: {', '.join(sorted(VALID_HEAD_FLOOR_CONDITIONS))}",
        )
        _check(0.0 < self.head_top_ratio <= 1.0, "naive.head_top_ratio must be in (0, 1]")
        _check(0.0 < self.head_relative_gamma <= 2.0, "naive.head_relative_gamma must be in (0, 2]")
        _check(self.head_max_scale >= 1.0, "naive.head_max_scale must be >= 1.0")
        _check(self.head_calib_start_step >= 0, "naive.head_calib_start_step must be >= 0")
        _check(self.head_calib_steps > 0, "naive.head_calib_steps must be positive")
        _check(self.head_raw_calib_steps > 0, "naive.head_raw_calib_steps must be positive")
        _check(bool(self.head_floor_layers), "naive.head_floor_layers must not be empty")
        _check(
            all(layer >= 0 for layer in self.head_floor_layers),
            "naive.head_floor_layers must be non-negative",
        )
        _check(self.head_min_baseline_mass >= 0.0, "naive.head_min_baseline_mass must be >= 0")

        # M3 validation
        _check(bool(self.cot_window_conditions), "naive.cot_window_conditions must not be empty")
        for cond in self.cot_window_conditions:
            parse_cot_window_condition(cond, default_soft_bias=self.cot_soft_bias)
        _check(self.cot_sink_tokens >= 0, "naive.cot_sink_tokens must be >= 0")
        _check(self.cot_soft_bias <= 0.0, "naive.cot_soft_bias must be <= 0.0")

        # M4 validation
        _check(bool(self.mrope_conditions), "naive.mrope_conditions must not be empty")
        for cond in self.mrope_conditions:
            parse_mrope_condition(cond)
        _check(self.mrope_refresh_offset >= 0, "naive.mrope_refresh_offset must be >= 0")
        _check(self.mrope_max_refreshes >= 0, "naive.mrope_max_refreshes must be >= 0")

        # M5 validation
        _check(bool(self.vcd_conditions), "naive.vcd_conditions must not be empty")
        bad_v = sorted(set(self.vcd_conditions) - VALID_VCD_CONDITIONS)
        _check(
            not bad_v,
            f"naive.vcd_conditions has unknown condition(s): {', '.join(bad_v)}; "
            f"valid: {', '.join(sorted(VALID_VCD_CONDITIONS))}",
        )
        _check(self.vcd_alpha >= 0.0, "naive.vcd_alpha must be >= 0.0")
        _check(0.0 <= self.vcd_beta < 1.0, "naive.vcd_beta must be in [0, 1)")
        _check(self.vcd_entropy_threshold >= 0.0, "naive.vcd_entropy_threshold must be >= 0.0")


register_section("naive", NaiveConfig)
