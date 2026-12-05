"""Tiny name -> object registries used by method and analysis plugins.

A method is a module with a ``@register_method("name")`` class; add the module
path to ``vreason.methods.METHOD_MODULES`` so lazy loading can find it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str, obj: Any) -> None:
        if name in self._items and self._items[name] is not obj:
            raise ValueError(f"{self.kind} {name!r} is already registered")
        self._items[name] = obj

    def get(self, name: str) -> Any:
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(self.names()) or "<none>"
            raise KeyError(f"unknown {self.kind} {name!r}; available: {available}") from exc

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items


METHODS = Registry("method")
ANALYSES = Registry("analysis")


def register_method(name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        cls.name = name
        METHODS.register(name, cls)
        return cls

    return deco


def register_analysis(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        ANALYSES.register(name, fn)
        return fn

    return deco
