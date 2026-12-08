"""Typed configuration section for the diagnostic experiments suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..config import ConfigError, register_section

BenchmarkKind = Literal["mathvista_orig", "vstar", "hrbench", "tsv", "jsonl"]
NoiseMode = Literal["standard", "matched"]
MaskFill = Literal["mean", "zero", "gaussian"]
SaliencyMethod = Literal["self_attn", "edge"]
VisionTextOrder = Literal["vision_first", "text_first"]

VALID_INJECT_CONDITIONS = frozenset({
    "baseline",
    "periodic_text",
    "periodic_vision",
    "periodic_vision_text",
    "periodic_random_gaussian",
    "periodic_random_tokens",
})


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class DiagConfig:
    """Configuration for ``diag_perturb``, ``diag_repeat``, and ``diag_inject``.

    Every field can be overridden via a JSON config file or ``--set diag.<key>=<val>``.
    """

    # --- Dataset & prompt I/O ---------------------------------------------
    benchmark: BenchmarkKind = "mathvista_orig"
    data_path: str | None = None
    image_root: str | None = None
    shuffle_samples: bool = False
    sample_seed: int = 0
    system_prompt: str | None = None
    mcq_instruction: str = (
        "Answer the following multiple-choice question. Think step by step, "
        "and on the last line write 'Answer: $LETTER' (without quotes)."
    )
    append_mcq_instruction: bool = True

    # --- Exp 2 & 3: Input perturbation & occlusion ------------------------
    perturb_conditions: tuple[str, ...] = (
        "clean",
        "no_image",
        "gaussian_noise",
        "random_mask_30",
        "saliency_mask_30",
        "low_saliency_mask_30",
        "random_mask_50",
        "saliency_mask_50",
    )
    noise_mode: NoiseMode = "standard"
    noise_seed: int = 42
    mask_fill: MaskFill = "mean"
    saliency_method: SaliencyMethod = "self_attn"
    saliency_layers: tuple[int, ...] = (16, 17, 18, 19, 24, 25, 26, 27, 30, 31, 32, 33)
    mask_grid_size: int = 14
    save_visual_samples: int = 12

    # --- Exp 4: Input image repetition ------------------------------------
    repeat_counts: tuple[int, ...] = (1, 2, 3, 5)

    # --- Exp 5, 6, 7, 8: Periodic mid-CoT injection -----------------------
    inject_conditions: tuple[str, ...] = (
        "baseline",
        "periodic_text",
        "periodic_vision",
        "periodic_vision_text",
        "periodic_random_gaussian",
        "periodic_random_tokens",
    )
    inject_interval: int = 512
    max_injections: int = 4
    inject_on_think_end_if_none: bool = True
    inject_prompt: str = "\nWait, let me check the image again.\n"
    vision_text_order: VisionTextOrder = "vision_first"
    inject_before_think_end_only: bool = True
    random_embed_seed: int = 42
    random_embed_scale: float = 1.0
    random_embed_deepstack: bool = False
    random_embed_3d_pos: bool = False

    # --- Exp 9: Multi-depth region & spatial attention tracing ------------
    trace_attention: bool = True
    shallow_layers: tuple[int, ...] = (2, 3, 4, 5)
    mid_layers: tuple[int, ...] = (16, 17, 18, 19)
    deep_layers: tuple[int, ...] = (30, 31, 32, 33)
    attn_every: int = 32
    attn_window_around_inject: int = 2
    save_spatial_maps: bool = True
    spatial_max_snapshots: int = 12
    seed: int = 0

    def __post_init__(self) -> None:
        _check(bool(self.perturb_conditions), "diag.perturb_conditions must not be empty")
        _check(self.mask_grid_size >= 2, "diag.mask_grid_size must be >= 2")
        _check(self.save_visual_samples >= 0, "diag.save_visual_samples must be >= 0")

        _check(bool(self.repeat_counts), "diag.repeat_counts must not be empty")
        _check(all(k >= 1 for k in self.repeat_counts), "diag.repeat_counts must all be >= 1")

        _check(bool(self.inject_conditions), "diag.inject_conditions must not be empty")
        unknown_inj = sorted(set(self.inject_conditions) - VALID_INJECT_CONDITIONS)
        _check(
            not unknown_inj,
            f"diag.inject_conditions has unknown condition(s): {', '.join(unknown_inj)}; "
            f"valid: {', '.join(sorted(VALID_INJECT_CONDITIONS))}",
        )
        _check(self.inject_interval > 0, "diag.inject_interval must be positive")
        _check(self.max_injections >= 0, "diag.max_injections must be >= 0")
        _check(self.random_embed_scale > 0, "diag.random_embed_scale must be positive")

        for field_name in ("shallow_layers", "mid_layers", "deep_layers", "saliency_layers"):
            layers = getattr(self, field_name)
            _check(bool(layers), f"diag.{field_name} must not be empty")
            _check(all(layer >= 0 for layer in layers), f"diag.{field_name} must be non-negative")
        _check(self.attn_every > 0, "diag.attn_every must be positive")
        _check(
            self.attn_window_around_inject >= 0,
            "diag.attn_window_around_inject must be >= 0",
        )
        _check(self.spatial_max_snapshots > 0, "diag.spatial_max_snapshots must be positive")


register_section("diag", DiagConfig)
