"""Optional prefill gate. Only question-derived intent and retrieved evidence are visible."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .config import SavpConfig
from .evidence import EvidenceSpec
from .retrieval import Proposal

if TYPE_CHECKING:
    from .static_pool import CropPlan


@dataclass(frozen=True)
class GateDecision:
    mode: str
    target_tokens: tuple[float, ...]
    proposed_tokens: int
    weak_targets: tuple[int, ...]
    utility_rejection: str | None


def _supported(p: Proposal, cfg: SavpConfig) -> bool:
    # Heatmap z-scores cannot substitute for independent detector confidence.
    detector = p.source in {"gdino", "gdino_local"} and p.score >= cfg.gate_detector_min
    mean = p.semantic is not None and p.semantic >= cfg.gate_similarity_min
    if cfg.evidence_gate == "detector":
        return detector
    if cfg.evidence_gate == "semantic":
        return mean
    if cfg.evidence_gate == "mean_joint":
        return detector or mean
    return detector or any(value is not None and value >= cfg.gate_similarity_min
                           for value in (p.core_similarity, p.context_similarity))


def apply_evidence_gate(plan: CropPlan, spec: EvidenceSpec, cfg: SavpConfig) -> CropPlan:
    """Decide before generating a random control, never changing the selected crop."""
    mode = cfg.evidence_gate
    if mode == "off" or plan.box is None:
        return plan
    if plan.random_iou is not None or not plan.selected:
        raise ValueError("Evidence gating requires the selected Full plan before random matching")
    # Continuous area proxy on the global grid, not the actual attended token count.
    footprints = tuple((r-l) * (b-t) * plan.global_tokens
                       for l, t, r, b in (p.box for p in plan.selected))
    weak = tuple(p.target for p in plan.selected if not _supported(p, cfg))
    relation = spec.evidence_type == "relation"
    color = spec.evidence_type == "attribute" and spec.attribute in {"color", "colour"}
    utility = None
    if relation and plan.density_gain < cfg.gate_relation_gain:
        utility = "low_relation_gain"
    elif (color or relation) and min(footprints) >= cfg.gate_target_tokens:
        utility = "large_on_global"

    decision = GateDecision(mode, footprints, plan.crop_tokens, weak, utility)
    reason = None
    if mode != "utility" and weak:
        reason = "weak_evidence"
    elif mode in {"utility", "combined"}:
        reason = utility
    if reason:
        return replace(plan, gate=decision, reason=reason, box=None, output_size=None, crop_tokens=0)
    return replace(plan, gate=decision)
