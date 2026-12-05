"""Configuration for the VisualSwap protocol plugin."""

from __future__ import annotations

from dataclasses import dataclass

from ...config import ConfigError, register_section


@dataclass(frozen=True)
class ProtocolConfig:
    stages: tuple[int, ...] = (1, 2, 3)
    prefill_prompt: str = (
        "Wait, let me check the figure again to make sure I haven't made a mistake."
    )
    multiturn_prompt: str = "Check the image again and re-examine."
    image_sequence: str = "<|vision_start|><|image_pad|><|vision_end|>"

    def __post_init__(self) -> None:
        if not self.stages:
            raise ConfigError("protocol.stages must not be empty")
        if not set(self.stages) <= {1, 2, 3, 4}:
            raise ConfigError("protocol.stages may only contain 1, 2, 3 or 4")


register_section("protocol", ProtocolConfig)
