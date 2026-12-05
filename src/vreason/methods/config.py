"""Configuration sections contributed by the built-in method plugins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..config import ConfigError, register_section

ReimageCondition = Literal["probe", "same_before", "same_after", "user_turn"]
FloorCondition = Literal[
    "probe",
    "probe_floor_mid",
    "probe_floor_all",
    "reimage",
    "reimage_floor_mid",
    "reimage_floor_all",
]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class ContextAblationConfig:
    ratios: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __post_init__(self) -> None:
        _check(all(0.0 <= r <= 1.0 for r in self.ratios),
               "context_ablation.ratios must be within [0, 1]")


@dataclass(frozen=True)
class AttentionProbeConfig:
    mode: Literal["main", "context"] = "main"
    layers: tuple[int, ...] | None = None
    max_fail: int = 12
    max_ok: int = 12
    max_steps: int = 100
    max_ra_tokens: int = 6000
    ratios: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __post_init__(self) -> None:
        _check(self.max_fail >= 0, "attention_probe.max_fail must be >= 0")
        _check(self.max_ok >= 0, "attention_probe.max_ok must be >= 0")
        _check(self.max_steps > 0, "attention_probe.max_steps must be positive")
        _check(self.max_ra_tokens > 0,
               "attention_probe.max_ra_tokens must be positive")
        _check(all(0.0 <= r <= 1.0 for r in self.ratios),
               "attention_probe.ratios must be within [0, 1]")


@dataclass(frozen=True)
class AttentionFloorConfig:
    tau: float = 0.05
    max_fail: int = 5
    max_ok: int = 5
    all_samples: bool = False
    reimage_condition: ReimageCondition | None = None
    conditions: tuple[FloorCondition, ...] | None = None

    def __post_init__(self) -> None:
        _check(0.0 <= self.tau <= 1.0, "attention_floor.tau must be within [0, 1]")
        _check(self.max_fail >= 0, "attention_floor.max_fail must be >= 0")
        _check(self.max_ok >= 0, "attention_floor.max_ok must be >= 0")


@dataclass(frozen=True)
class AttentionAmplifyConfig:
    alphas: tuple[float, ...] = (2.0,)
    max_fail: int = 10
    max_ok: int = 10

    def __post_init__(self) -> None:
        _check(bool(self.alphas), "attention_amplify.alphas must not be empty")
        _check(all(a > 0 for a in self.alphas),
               "attention_amplify.alphas must be positive")
        _check(self.max_fail >= 0, "attention_amplify.max_fail must be >= 0")
        _check(self.max_ok >= 0, "attention_amplify.max_ok must be >= 0")


@dataclass(frozen=True)
class ReimageConfig:
    conditions: tuple[ReimageCondition, ...] = (
        "probe", "same_before", "same_after", "user_turn",
    )
    max_fail: int = 10
    max_ok: int = 10

    def __post_init__(self) -> None:
        _check(bool(self.conditions), "reimage.conditions must not be empty")
        _check(self.max_fail >= 0, "reimage.max_fail must be >= 0")
        _check(self.max_ok >= 0, "reimage.max_ok must be >= 0")


register_section("context_ablation", ContextAblationConfig)
register_section("attention_probe", AttentionProbeConfig)
register_section("attention_floor", AttentionFloorConfig)
register_section("attention_amplify", AttentionAmplifyConfig)
register_section("reimage", ReimageConfig)
