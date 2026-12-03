"""Shared plumbing for experiment methods.

A method is a class with ``name`` and ``run(ctx)``. ``RunContext`` carries the
resolved model, config, output path and sharding so methods stay short and new
ones can be added without touching the CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ..backends.spec import ModelSpec, spec_for
from ..config import ExperimentConfig
from ..utils.logging import get_logger


@dataclass
class RunContext:
    method: str
    cfg: ExperimentConfig
    model_path: Path
    output: Path
    logger: object | None = None
    spec: ModelSpec = field(init=False)
    gpu: str = field(init=False)
    shard_index: int = field(init=False)
    shard_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        self.output = Path(self.output)
        self.spec = spec_for(self.model_path, self.cfg)
        self.gpu = self.cfg.runtime.gpu
        self.shard_index = self.cfg.runtime.shard_index
        self.shard_count = self.cfg.runtime.shard_count
        if self.logger is None:
            self.logger = get_logger(self.method)

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def set_gpu(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    def shard(self, items: list) -> list:
        if self.shard_count <= 1:
            return items
        return items[self.shard_index:: self.shard_count]

    def done_keys(self, path: Path | None = None, fields: tuple[str, ...] = ("id", "condition"),
                  glob: str | None = None) -> dict[tuple, dict]:
        """Read previously written records for resume."""
        import json

        path = Path(path) if path else self.output
        files = [path]
        if glob:
            files = sorted(path.parent.glob(glob))
        done: dict[tuple, dict] = {}
        for p in files:
            if not p.exists():
                continue
            with open(p, "r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    done.setdefault(tuple(rec.get(f) for f in fields), rec)
        return done

    def open_output(self, resume: bool = False):
        if resume:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            return open(self.output, "a", encoding="utf-8")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        return open(self.output, "w", encoding="utf-8")


class BaseMethod:
    name = ""

    def run(self, ctx: RunContext) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def __call__(self, ctx: RunContext) -> None:
        self.run(ctx)
