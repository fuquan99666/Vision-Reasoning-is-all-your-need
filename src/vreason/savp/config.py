"""Typed configuration section and condition profile resolver for SAVP-CoT."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from ..config import ConfigError, register_section

SaliencyBackendKind = Literal[
    "gdino_siglip",
    "gdino_only",
    "siglip_only",
    "self_attn",
    "grid",
    "random",
    "none",
]
SinkModeKind = Literal["none", "mask", "prune_kv"]
ReanchorModeKind = Literal["none", "inplace_mrope", "prcr_append"]
CalibModeKind = Literal["saliency_check", "fit_thresholds", "phase1_retrieval"]
TriggerModeKind = Literal[
    "never",
    "periodic",
    "random",
    "entropy_only",
    "keyword_only",
    "adaptive",
]

STATIC_CONDITIONS = frozenset({"savp_static", "random_crop"})
COMPRESSED = {"replay_c256": 256, "replay_c512": 512}
SEMANTIC = frozenset({"replay_s1", "replay_s2"})
REGROUND = frozenset({"replay_search", "replay_r1", "replay_r2", "replay_demand", "replay_late", "replay_adaptive"})
EXPERIMENTS = SEMANTIC | REGROUND | set(COMPRESSED) | {"replay_rebuild", "replay_rebuild_all"}
VIEW_CONDITIONS = EXPERIMENTS | frozenset({"replay_global", "replay_joint", "replay_local_pool", "replay_joint_pool"})
REPLAY_CONDITIONS = VIEW_CONDITIONS | frozenset({"replay_fixed", "replay_entropy", "replay_reflection"})
PLANNED_CONDITIONS = STATIC_CONDITIONS | REPLAY_CONDITIONS

VALID_SAVP_CONDITIONS = frozenset({
    *PLANNED_CONDITIONS,
    # Stage 0 -> Stage 4 progressive presets
    "baseline",
    "early_stop_only",
    "apcd_only",
    "stage1_ctrl",
    "stage2_static",
    "stage3a_dyn_noreset",
    "stage3_full",
    "stage4_full",
    "stage4_prcr_append",
    # H2 Trigger Gate falsification ablations (run with dynamic pool + reset)
    "trig_never",
    "trig_periodic_256",
    "trig_periodic_512",
    "trig_random_matched",
    "trig_entropy_only",
    "trig_keyword_only",
    "trig_adaptive",
    # H3 Saliency & Write-Gate falsification ablations
    "pool_grid",
    "pool_random",
    "pool_self_attn",
    "pool_gdino_top1_nogate",
    "pool_gdino_only",
    "pool_siglip_only",
    "pool_gdino_siglip",
})


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class ConditionProfile:
    """Orthogonal execution flags resolved from a SAVP condition name."""

    name: str
    use_early_stop: bool = False
    use_apcd: bool = False
    use_static_pool: bool = False
    use_dynamic_pool: bool = False
    trigger_mode: TriggerModeKind = "never"
    periodic_interval_override: int | None = None
    saliency_backend: SaliencyBackendKind = "gdino_siglip"
    threshold_free_top1: bool = False
    use_context_reset: bool = False
    sink_mode: SinkModeKind = "none"
    reanchor_mode: ReanchorModeKind = "none"


@dataclass(frozen=True)
class SavpConfig:
    """Configuration section ``cfg.savp`` (overridable via JSON or ``--set savp.<key>=<val>``)."""

    # --- Execution & calibration split ------------------------------------
    conditions: tuple[str, ...] = (
        "baseline",
        "stage1_ctrl",
        "stage2_static",
        "stage3_full",
        "stage4_full",
    )
    sample_offset: int = 0
    calibration_file: str | None = None

    # --- Module 2: External saliency & Write Gate -------------------------
    saliency_backend: SaliencyBackendKind = "gdino_siglip"
    gdino_model: str = "IDEA-Research/grounding-dino-tiny"
    siglip_model: str = "google/siglip2-base-patch16-384"
    saliency_device: str = "auto"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    siglip_z_threshold: float = 1.8
    threshold_free_top1: bool = False
    max_slots: int = 3
    iou_dedup_threshold: float = 0.60
    min_area_ratio: float = 0.01
    max_area_ratio: float = 0.70
    crop_padding_ratio: float = 0.10
    crop_min_side: int = 224
    crop_max_pixels: int = 524288
    save_crop_previews: bool = True
    saliency_cache_dir: str | None = None

    # Isolated Phase 1 comparison. Legacy pool/H3 profiles are unchanged.
    retrieval_dir: str | None = None
    replay_recompute: bool = False
    replay_verify: bool = False
    random_repeat: int = 0
    candidate_threshold: float = 0.20
    min_density_gain: float = 1.25
    static_max_area: float = 0.60
    static_max_zoom: float = 4.0
    attribute_padding: float = 0.15
    context_padding: float = 0.25
    relation_padding: float = 0.10
    ocr_padding: float = 0.20
    local_search: bool = True
    semantic_rerank: bool = True
    refine_attributes: bool = False
    # Only affects refined attribute targets. Keep the relation policy invariant.
    refinement_policy: Literal["full", "off", "top2", "adaptive"] = "full"
    evidence_gate: Literal["off", "detector", "semantic", "mean_joint", "reliability",
                           "utility", "combined"] = "off"
    gate_detector_min: float = 0.50
    gate_similarity_min: float = 0.08
    gate_target_tokens: float = 4.0
    gate_relation_gain: float = 4.0

    # --- Module 4A & Trigger Gate: Self-calibrating online entropy --------
    warmup_tokens: int = 32
    ema_alpha: float = 0.05
    z_trig: float = 2.0
    gamma_stop: float = 0.60
    stop_window: int = 24
    min_think_tokens: int = 32
    min_trigger_gap: int = 64
    max_reflections: int = 2
    periodic_interval: int = 512
    random_trigger_prob: float = 0.12

    # --- Module 3 & 4B: DeepStack mount, Context Reset, Sink, 3D M-RoPE ---
    enable_context_reset: bool = True
    mount_cue_text: str = "\n"
    sink_mode: SinkModeKind = "mask"
    sink_value_layers: tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)
    sink_mad_k: float = 2.5
    max_sink_drop_frac: float = 0.25
    reanchor_mode: ReanchorModeKind = "inplace_mrope"
    reanchor_offset: int = 16

    # --- Module 4C: Answer-Step Pool Contrastive Decoding (APCD) ----------
    apcd_alpha: float = 0.5
    apcd_beta: float = 0.1
    apcd_max_answer_tokens: int = 32

    # --- Stage 0: Offline calibration & sanity check ----------------------
    calib_mode: CalibModeKind = "saliency_check"
    calib_thinking_records: str | None = None
    calib_instruct_records: str | None = None

    def __post_init__(self) -> None:
        _check(bool(self.conditions), "savp.conditions must not be empty")
        bad = sorted(set(self.conditions) - VALID_SAVP_CONDITIONS)
        _check(
            not bad,
            f"savp.conditions has unknown condition(s): {', '.join(bad)}; "
            f"valid: {', '.join(sorted(VALID_SAVP_CONDITIONS))}",
        )
        _check(self.sample_offset >= 0, "savp.sample_offset must be >= 0")

        _check(0.0 <= self.box_threshold <= 1.0, "savp.box_threshold must be in [0, 1]")
        _check(0.0 <= self.text_threshold <= 1.0, "savp.text_threshold must be in [0, 1]")
        _check(self.siglip_z_threshold >= 0.0, "savp.siglip_z_threshold must be >= 0")
        _check(self.max_slots >= 1, "savp.max_slots must be >= 1")
        _check(0.0 < self.iou_dedup_threshold <= 1.0, "savp.iou_dedup_threshold must be in (0, 1]")
        _check(
            0.0 <= self.min_area_ratio < self.max_area_ratio <= 1.0,
            "savp area ratios must satisfy 0 <= min_area_ratio < max_area_ratio <= 1",
        )
        _check(0.0 <= self.crop_padding_ratio <= 0.5, "savp.crop_padding_ratio must be in [0, 0.5]")
        _check(self.crop_min_side >= 16, "savp.crop_min_side must be >= 16")
        _check(self.crop_max_pixels >= 1024, "savp.crop_max_pixels must be >= 1024")

        _check(self.random_repeat >= 0, "savp.random_repeat must be nonnegative")
        _check(0 <= self.candidate_threshold <= 1, "invalid candidate_threshold")
        _check(0 < self.static_max_area <= 1 and self.static_max_zoom >= 1, "invalid static crop limits")
        _check(self.min_density_gain >= 0, "invalid min_density_gain")
        _check(0 <= self.gate_detector_min <= 1 and -1 <= self.gate_similarity_min <= 1,
               "invalid evidence gate confidence threshold")
        _check(self.gate_target_tokens > 0 and self.gate_relation_gain >= 1,
               "invalid evidence gate utility threshold")
        if self.evidence_gate in {"semantic", "mean_joint", "reliability", "combined"}:
            _check(self.semantic_rerank and self.saliency_backend == "gdino_siglip",
                   "semantic evidence gates require gdino_siglip and semantic_rerank")
        _check(all(0 <= pad <= 1 for pad in (self.attribute_padding, self.context_padding,
                                             self.relation_padding, self.ocr_padding)), "invalid static padding")
        _check(self.warmup_tokens >= 4, "savp.warmup_tokens must be >= 4")
        _check(0.0 < self.ema_alpha <= 1.0, "savp.ema_alpha must be in (0, 1]")
        _check(self.z_trig > 0.0, "savp.z_trig must be > 0")
        _check(0.0 < self.gamma_stop <= 2.0, "savp.gamma_stop must be in (0, 2]")
        _check(self.stop_window >= 4, "savp.stop_window must be >= 4")
        _check(self.min_think_tokens >= 4, "savp.min_think_tokens must be >= 4")
        _check(self.min_trigger_gap >= 1, "savp.min_trigger_gap must be >= 1")
        _check(self.max_reflections >= 0, "savp.max_reflections must be >= 0")
        _check(self.periodic_interval >= 1, "savp.periodic_interval must be >= 1")
        _check(0.0 <= self.random_trigger_prob <= 1.0, "savp.random_trigger_prob must be in [0, 1]")

        _check(bool(self.sink_value_layers), "savp.sink_value_layers must not be empty")
        _check(
            all(layer >= 0 for layer in self.sink_value_layers),
            "savp.sink_value_layers must be non-negative",
        )
        _check(self.sink_mad_k > 0.0, "savp.sink_mad_k must be > 0")
        _check(0.0 <= self.max_sink_drop_frac <= 0.5, "savp.max_sink_drop_frac must be in [0, 0.5]")
        _check(self.reanchor_offset >= 0, "savp.reanchor_offset must be >= 0")

        _check(self.apcd_alpha >= 0.0, "savp.apcd_alpha must be >= 0")
        _check(0.0 <= self.apcd_beta < 1.0, "savp.apcd_beta must be in [0, 1)")
        _check(self.apcd_max_answer_tokens >= 1, "savp.apcd_max_answer_tokens must be >= 1")


def resolve_condition_profile(cond_name: str, cfg: SavpConfig) -> ConditionProfile:
    """Map a condition name plus ``SavpConfig`` overrides into orthogonal execution flags."""
    if cond_name not in VALID_SAVP_CONDITIONS:
        raise ConfigError(f"unknown savp condition {cond_name!r}")

    backend = cfg.saliency_backend
    top1 = cfg.threshold_free_top1
    reset = cfg.enable_context_reset
    sink = cfg.sink_mode if cfg.sink_mode != "none" else "mask"
    reanchor = cfg.reanchor_mode if cfg.reanchor_mode != "none" else "inplace_mrope"

    if cond_name in PLANNED_CONDITIONS:
        return ConditionProfile(name=cond_name, use_static_pool=True, saliency_backend=backend)
    if cond_name == "baseline":
        return ConditionProfile(name=cond_name, saliency_backend="none")
    if cond_name == "early_stop_only":
        return ConditionProfile(name=cond_name, use_early_stop=True, saliency_backend="none")
    if cond_name == "apcd_only":
        return ConditionProfile(name=cond_name, use_apcd=True, saliency_backend="none")
    if cond_name == "stage1_ctrl":
        return ConditionProfile(
            name=cond_name, use_early_stop=True, use_apcd=True, saliency_backend="none"
        )
    if cond_name == "stage2_static":
        return ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            saliency_backend=backend,
            threshold_free_top1=top1,
        )
    if cond_name == "stage3a_dyn_noreset":
        return ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            use_dynamic_pool=True,
            trigger_mode="adaptive",
            saliency_backend=backend,
            threshold_free_top1=top1,
            use_context_reset=False,
        )
    if cond_name == "stage3_full":
        return ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            use_dynamic_pool=True,
            trigger_mode="adaptive",
            saliency_backend=backend,
            threshold_free_top1=top1,
            use_context_reset=reset,
        )
    if cond_name == "stage4_full":
        return ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            use_dynamic_pool=True,
            trigger_mode="adaptive",
            saliency_backend=backend,
            threshold_free_top1=top1,
            use_context_reset=reset,
            sink_mode=sink,
            reanchor_mode=reanchor,
        )
    if cond_name == "stage4_prcr_append":
        return ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            use_dynamic_pool=True,
            trigger_mode="adaptive",
            saliency_backend=backend,
            threshold_free_top1=top1,
            use_context_reset=reset,
            sink_mode=sink,
            reanchor_mode="prcr_append",
        )

    # H2: Trigger Gate falsification ablations (static+dynamic pool, reset enabled, no Stage-4 reanchor
    # unless explicitly configured; keep Stage-3 backbone clean to isolate the trigger gate).
    if cond_name.startswith("trig_"):
        base_trig = ConditionProfile(
            name=cond_name,
            use_early_stop=True,
            use_apcd=True,
            use_static_pool=True,
            use_dynamic_pool=True,
            saliency_backend=backend,
            threshold_free_top1=top1,
            use_context_reset=reset,
        )
        if cond_name == "trig_never":
            return replace(base_trig, use_dynamic_pool=False, trigger_mode="never")
        if cond_name == "trig_periodic_256":
            return replace(base_trig, trigger_mode="periodic", periodic_interval_override=256)
        if cond_name == "trig_periodic_512":
            return replace(base_trig, trigger_mode="periodic", periodic_interval_override=512)
        if cond_name == "trig_random_matched":
            return replace(base_trig, trigger_mode="random")
        if cond_name == "trig_entropy_only":
            return replace(base_trig, trigger_mode="entropy_only")
        if cond_name == "trig_keyword_only":
            return replace(base_trig, trigger_mode="keyword_only")
        if cond_name == "trig_adaptive":
            return replace(base_trig, trigger_mode="adaptive")

    # H3: Saliency & Write-Gate falsification ablations
    base_pool = ConditionProfile(
        name=cond_name,
        use_early_stop=True,
        use_apcd=True,
        use_static_pool=True,
        use_dynamic_pool=True,
        trigger_mode="adaptive",
        use_context_reset=reset,
    )
    if cond_name == "pool_grid":
        return replace(base_pool, saliency_backend="grid", threshold_free_top1=True)
    if cond_name == "pool_random":
        return replace(base_pool, saliency_backend="random", threshold_free_top1=True)
    if cond_name == "pool_self_attn":
        return replace(base_pool, saliency_backend="self_attn", threshold_free_top1=False)
    if cond_name == "pool_gdino_top1_nogate":
        return replace(base_pool, saliency_backend="gdino_only", threshold_free_top1=True)
    if cond_name == "pool_gdino_only":
        return replace(base_pool, saliency_backend="gdino_only", threshold_free_top1=False)
    if cond_name == "pool_siglip_only":
        return replace(base_pool, saliency_backend="siglip_only", threshold_free_top1=False)
    if cond_name == "pool_gdino_siglip":
        return replace(base_pool, saliency_backend="gdino_siglip", threshold_free_top1=False)

    raise ConfigError(f"unhandled savp condition {cond_name!r}")


register_section("savp", SavpConfig)
