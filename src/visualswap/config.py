"""Typed experiment configuration.

Every runtime default lives here exactly once. JSON files, ``--set`` overrides
and CLI flags are merged into a single :class:`ExperimentConfig`, so methods
never read raw dictionary keys or scattered module constants.

Unknown keys and wrong value types fail immediately with the dotted path of the
offending option, e.g. ``generation.chunk_size``.
"""

from __future__ import annotations

import json
import math
import types
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


class ConfigError(ValueError):
    """An unknown option, a wrong type, or an out-of-range value."""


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
class DatasetConfig:
    subset: str = "MathVista_MINI"
    max_samples: int | None = None
    data_dir: str | None = None

    def __post_init__(self) -> None:
        _check(bool(self.subset), "dataset.subset must not be empty")
        if self.max_samples is not None:
            _check(self.max_samples > 0, "dataset.max_samples must be positive")


@dataclass(frozen=True)
class ModelConfig:
    """Qwen3-VL defaults; override for a different checkpoint."""

    image_token_id: int = 151655
    think_end: str = "</think>"
    trace_layers: tuple[int, ...] = (18, 19, 20, 21)

    def __post_init__(self) -> None:
        _check(bool(self.trace_layers), "model.trace_layers must not be empty")
        _check(all(layer >= 0 for layer in self.trace_layers),
               "model.trace_layers must be non-negative")


@dataclass(frozen=True)
class RuntimeConfig:
    gpu: str = "0"
    shard_index: int = 0
    shard_count: int = 1
    resume: bool = False
    smoke: bool = False

    def __post_init__(self) -> None:
        _check(self.shard_count > 0, "runtime.shard_count must be positive")
        _check(0 <= self.shard_index < self.shard_count,
               "runtime.shard_index must satisfy 0 <= index < shard_count")


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 8192
    probe_max_new_tokens: int = 512
    chunk_size: int = 16
    temperature: float = 0.1
    top_p: float = 1.0
    top_k: int = -1
    presence_penalty: float = 0.0
    max_model_len: int = 32768
    gpu_mem_util: float = 0.35
    kv_cache_gb: int = 16
    max_num_seqs: int = 16
    max_pixels: int = 16777216
    min_pixels: int = 65536
    limit_images: int = 8
    limit_videos: int = 1

    def __post_init__(self) -> None:
        _check(self.max_new_tokens > 0, "generation.max_new_tokens must be positive")
        _check(self.probe_max_new_tokens > 0,
               "generation.probe_max_new_tokens must be positive")
        _check(self.chunk_size > 0, "generation.chunk_size must be positive")
        _check(self.temperature >= 0, "generation.temperature must be >= 0")
        _check(self.max_model_len > 0, "generation.max_model_len must be positive")
        _check(0 < self.gpu_mem_util <= 1,
               "generation.gpu_mem_util must be in (0, 1]")
        _check(self.kv_cache_gb > 0, "generation.kv_cache_gb must be positive")
        _check(self.max_num_seqs > 0, "generation.max_num_seqs must be positive")
        _check(self.min_pixels <= self.max_pixels,
               "generation.min_pixels must not exceed max_pixels")
        _check(self.limit_images >= 0, "generation.limit_images must be >= 0")
        _check(self.limit_videos >= 0, "generation.limit_videos must be >= 0")


@dataclass(frozen=True)
class ProtocolConfig:
    stages: tuple[int, ...] = (1, 2, 3)
    prefill_prompt: str = (
        "Wait, let me check the figure again to make sure I haven't made a mistake."
    )
    multiturn_prompt: str = "Check the image again and re-examine."
    image_sequence: str = "<|vision_start|><|image_pad|><|vision_end|>"

    def __post_init__(self) -> None:
        _check(bool(self.stages), "protocol.stages must not be empty")
        _check(set(self.stages) <= {1, 2, 3, 4},
               "protocol.stages may only contain 1, 2, 3 or 4")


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


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    context_ablation: ContextAblationConfig = field(
        default_factory=ContextAblationConfig)
    attention_probe: AttentionProbeConfig = field(
        default_factory=AttentionProbeConfig)
    attention_floor: AttentionFloorConfig = field(
        default_factory=AttentionFloorConfig)
    attention_amplify: AttentionAmplifyConfig = field(
        default_factory=AttentionAmplifyConfig)
    reimage: ReimageConfig = field(default_factory=ReimageConfig)


@dataclass(frozen=True)
class SummaryConfig:
    root: str | None = None
    models: tuple[str, ...] | None = None
    paper: bool = True


def _type_name(tp: Any) -> str:
    if tp is type(None):
        return "null"
    origin = get_origin(tp)
    if origin is Literal:
        return "|".join(repr(value) for value in get_args(tp))
    if origin in (Union, types.UnionType):
        return " | ".join(_type_name(arg) for arg in get_args(tp))
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return f"list[{_type_name(args[0])}]"
        return "[" + ", ".join(_type_name(arg) for arg in args) + "]"
    if is_dataclass(tp):
        return tp.__name__
    return getattr(tp, "__name__", str(tp))


def _as_bool(value: Any, path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
    raise ConfigError(f"{path}: expected bool, got {value!r}")


def _as_int(value: Any, path: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{path}: expected int, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise ConfigError(f"{path}: expected int, got {value!r}")


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{path}: expected float, got {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError as exc:
            raise ConfigError(f"{path}: expected float, got {value!r}") from exc
    else:
        raise ConfigError(f"{path}: expected float, got {value!r}")
    if not math.isfinite(number):
        raise ConfigError(f"{path}: expected a finite float, got {value!r}")
    return number


def _convert(tp: Any, value: Any, path: str) -> Any:
    if tp is Any:
        return value
    origin = get_origin(tp)

    if is_dataclass(tp):
        return _build(tp, value, path)
    if origin is Literal:
        allowed = get_args(tp)
        if value not in allowed:
            choices = ", ".join(repr(item) for item in allowed)
            raise ConfigError(f"{path}: expected one of {choices}, got {value!r}")
        return value
    if origin in (Union, types.UnionType):
        variants = get_args(tp)
        if value is None:
            if type(None) in variants:
                return None
            raise ConfigError(f"{path}: expected {_type_name(tp)}, got null")
        errors: list[str] = []
        for variant in variants:
            if variant is type(None):
                continue
            try:
                return _convert(variant, value, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{path}: expected {_type_name(tp)}, got {value!r}")
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        args = get_args(tp)
        if not args:
            return tuple(value)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(
                _convert(args[0], item, f"{path}[{i}]")
                for i, item in enumerate(value)
            )
        if len(value) != len(args):
            raise ConfigError(
                f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _convert(arg, item, f"{path}[{i}]")
            for i, (arg, item) in enumerate(zip(args, value))
        )
    if tp is bool:
        return _as_bool(value, path)
    if tp is int:
        return _as_int(value, path)
    if tp is float:
        return _as_float(value, path)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected str, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported option type {tp!r}")


def _build(cls: Any, data: Any, path: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected an object, got {data!r}")
    hints = get_type_hints(cls)
    declared = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - declared)
    if unknown:
        valid = ", ".join(sorted(declared))
        raise ConfigError(
            f"{path}: unknown option(s) {', '.join(unknown)}; valid options: {valid}")
    kwargs = {}
    for item in fields(cls):
        if item.name in data:
            field_path = f"{path}.{item.name}" if path else item.name
            kwargs[item.name] = _convert(hints[item.name], data[item.name], field_path)
    return cls(**kwargs)


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def _assign_dotted(target: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    if any(not part for part in parts):
        raise ConfigError(f"invalid dotted option {key!r}")
    current = target
    for part in parts[:-1]:
        node = current.setdefault(part, {})
        if not isinstance(node, dict):
            raise ConfigError(f"conflicting override path {key!r}")
        current = node
    leaf = parts[-1]
    if isinstance(current.get(leaf), dict):
        raise ConfigError(f"conflicting override path {key!r}")
    current[leaf] = value


def parse_overrides(items: list[str] | tuple[str, ...] | None) -> dict[str, Any]:
    """Turn ``["generation.chunk_size=8", ...]`` into a nested mapping."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ConfigError(f"override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        _assign_dotted(out, key.strip(), _coerce(value.strip()))
    return out


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read_object(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"config must be a JSON object: {path}")
    return data


def _load(cls: Any, root_name: str, path: str | Path | None,
          overrides: Mapping[str, Any] | None) -> Any:
    data: dict[str, Any] = _read_object(path) if path else {}
    if overrides:
        data = _deep_merge(data, overrides)
    try:
        return _build(cls, data, root_name)
    except ConfigError as exc:
        if path:
            raise ConfigError(f"{path}: {exc}") from exc
        raise


def load_experiment_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> ExperimentConfig:
    return _load(ExperimentConfig, "config", path, overrides)


def load_summary_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    root: str | None = None,
) -> SummaryConfig:
    merged: dict[str, Any] = dict(overrides or {})
    if root is not None:
        merged["root"] = root
    return _load(SummaryConfig, "summary", path, merged)
