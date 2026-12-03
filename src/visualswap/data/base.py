"""Shared helpers for turning raw benchmark rows into prompt segments."""

from __future__ import annotations

import ast
import base64
import io
import math
from typing import Any

from PIL import Image

Segment = tuple[str, Any]  # ("image", PIL.Image) or ("text", str)


def pil_from(raw: Any) -> Image.Image:
    if isinstance(raw, dict):
        raw = raw.get("bytes")
    if isinstance(raw, str):
        raw = base64.b64decode(raw)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def maybe_list(value: Any) -> Any:
    if isinstance(value, str) and value[:1] == "[":
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    return value


def is_nan(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value) == "nan"


def clean(value: Any) -> Any:
    return None if is_nan(value) else value


def segments_to_content(segments: list[Segment]) -> tuple[list[dict], list[Image.Image]]:
    content, images = [], []
    for typ, val in segments:
        if typ == "image":
            content.append({"type": "image"})
            images.append(val)
        else:
            content.append({"type": "text", "text": val})
    return content, images


def image_list(sample_segments: list[Segment]) -> list[Image.Image]:
    return [val for typ, val in sample_segments if typ == "image"]


def text_list(sample_segments: list[Segment]) -> list[str]:
    return [val for typ, val in sample_segments if typ == "text"]
