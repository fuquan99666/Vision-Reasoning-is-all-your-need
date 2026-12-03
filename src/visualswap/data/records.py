"""Typed access to saved VisualSwap generations used by mechanism methods.

The JSONL files are validated into :class:`StageRecord` before any model is
loaded. A malformed line or a changed field type therefore fails immediately
with ``path:line`` instead of surfacing as a ``KeyError`` mid-run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..paths import ROOT


class RecordValidationError(ValueError):
    """A saved generation does not match the expected record schema."""


@dataclass(frozen=True)
class StageRecord:
    id: str
    output: str
    score: float
    pred: str | float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(
        cls, row: Any, *, source: str | Path, line: int
    ) -> StageRecord:
        if not isinstance(row, Mapping):
            _fail(source, line, f"expected a JSON object, got {type(row).__name__}")
        missing = [key for key in ("id", "output", "score") if key not in row]
        if missing:
            _fail(source, line, f"missing required field(s): {', '.join(missing)}")

        record_id = row["id"]
        if not isinstance(record_id, str) or not record_id:
            _fail(source, line, f"field 'id' must be a non-empty string, got {record_id!r}")

        output = row["output"]
        if not isinstance(output, str):
            _fail(source, line, f"field 'output' must be a string, got {output!r}")

        score = _as_score(row["score"], source, line)
        pred = _as_pred(row.get("pred"), source, line)
        extra = {
            key: value for key, value in row.items()
            if key not in {"id", "output", "score", "pred"}
        }
        return cls(id=record_id, output=output, score=score, pred=pred, extra=extra)


def _fail(source: str | Path, line: int, message: str) -> None:
    raise RecordValidationError(f"{source}:{line}: {message}")


def _as_score(value: Any, source: str | Path, line: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(source, line, f"field 'score' must be a number, got {value!r}")
    if not math.isfinite(value):
        _fail(source, line, f"field 'score' must be finite, got {value!r}")
    return float(value)


def _as_pred(value: Any, source: str | Path, line: int) -> str | float | None:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(source, line,
              f"field 'pred' must be a string, number or null, got {value!r}")
    if not math.isfinite(value):
        _fail(source, line, f"field 'pred' must be finite, got {value!r}")
    return float(value)


def load_records(
    path: str | Path,
    *,
    allow_truncated_tail: bool = False,
) -> dict[str, StageRecord]:
    """Load and validate one JSONL file; missing files yield an empty mapping.

    ``allow_truncated_tail`` ignores a final line without a newline that does
    not parse, which is what a killed writer leaves behind; resume redoes it.
    """
    p = Path(path)
    if not p.exists():
        return {}
    records: dict[str, StageRecord] = {}
    with p.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
        for line_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if (allow_truncated_tail and line_no == len(lines)
                        and not line.endswith("\n")):
                    break
                raise RecordValidationError(
                    f"{p}:{line_no}: invalid JSON: {exc.msg}") from exc
            record = StageRecord.from_dict(row, source=p, line=line_no)
            records[record.id] = record
    return records


def results_dir(
    model_name: str,
    root: str | Path | None = None,
    subset: str = "MathVista_MINI",
    prefer_rescored: bool = True,
) -> Path:
    root = Path(root) if root else ROOT / "results"
    rescored = root / "visualswap_rescored" / model_name
    raw = root / "visualswap" / model_name
    if prefer_rescored and rescored.exists() and any(rescored.glob(f"{subset}_exp*.jsonl")):
        return rescored
    return raw


def load_stage_records(
    model_name: str,
    root: str | Path | None = None,
    subset: str = "MathVista_MINI",
    exps: tuple[int, ...] = (1, 2, 3, 4),
    prefer_rescored: bool = True,
) -> dict[int, dict[str, StageRecord]]:
    base = results_dir(model_name, root, subset, prefer_rescored)
    out: dict[int, dict[str, StageRecord]] = {
        exp: load_records(base / f"{subset}_exp{exp}.jsonl") for exp in exps
    }
    if not out.get(1) and not out.get(3):
        raise FileNotFoundError(
            f"VisualSwap generations not found under {base}. Run the `visualswap` "
            "method first (and optionally `rescore`)."
        )
    return out


def _tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def select_samples(
    recs: dict[int, dict[str, StageRecord]],
    n_fail: int,
    n_ok: int,
    tokenizer=None,
    max_tokens: int | None = None,
    need_exp2: bool = False,
    length_exp: int = 3,
) -> tuple[list[str], list[str]]:
    """Split base-correct samples into probe failures and successes.

    ``n_fail``/``n_ok`` are caps; the original experiments interleaved them.
    ``length_exp`` picks which generation to measure for the token budget
    (attention tracing filters on R_a, behavioural probes on the probe output).
    """
    required = {1, 3} | ({2} if need_exp2 else set())
    ids = set(recs[1])
    for exp in required - {1}:
        ids &= set(recs.get(exp, {}))
    ids = sorted(ids)
    fails = [i for i in ids if recs[1][i].score == 1 and recs[3][i].score == 0]
    oks = [i for i in ids if recs[1][i].score == 1 and recs[3][i].score == 1]

    if tokenizer is not None and max_tokens:
        def fits(i: str) -> bool:
            row = recs.get(length_exp, {}).get(i)
            return row is not None and _tokens(tokenizer, row.output) <= max_tokens

        fails = [i for i in fails if fits(i)]
        oks = [i for i in oks if fits(i)]
    return fails[:n_fail], oks[:n_ok]
