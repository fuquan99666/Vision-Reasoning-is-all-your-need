"""Unified benchmark input/output interface for diagnostic experiments.

Every diagnostic method operates on the same typed contract:
  - Input sample: :class:`DiagSample`
  - Scored output: :class:`DiagScore`

Built-in benchmark adapters cover the three core benchmarks agreed by the team:
  1. ``mathvista_orig`` — MathVista_MINI (or other VLMEvalKit TSVs under ``data/visualswap_orig/``)
  2. ``vstar``          — V*Bench (supports VLMEvalKit ``VStarBench.tsv``, HF ``test_questions.jsonl``
                          + image folder, or HF ``.parquet``)
  3. ``hrbench``        — HRBench-8K / 4K (supports VLMEvalKit ``HRBench8K.tsv`` / ``HRBench4K.tsv``
                          or HF ``.parquet``)

Plus two generic adapters for seamless future extension:
  4. ``tsv``            — Any VLMEvalKit-format TSV (``index/id, image, question, A..J, answer``)
  5. ``jsonl``          — Any JSONL file (``{"id", "image", "question", "answer", "choices"?, ...}``)

Custom loaders can also be registered via :func:`register_benchmark`.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from ..core.data import clean, is_nan, maybe_list, pil_from
from ..paths import DATA_DIR
from ..plugins.visualswap.parsers import parse_pred
from ..plugins.visualswap.scoring import (
    gold_rhs_number,
    is_var_equation,
    map_number_to_choice,
    score_expr,
    score_mcq_letter,
    score_open,
)

# Large base64-encoded images in VLMEvalKit TSV files require raising the CSV field limit.
try:
    csv.field_size_limit(2**31 - 1)
except OverflowError:  # pragma: no cover - 32-bit platforms
    csv.field_size_limit(2**28)

OPTION_LETTERS = tuple("ABCDEFGHIJ")


@dataclass
class DiagSample:
    """Standard input contract consumed by all diagnostic methods."""

    id: str
    benchmark: str
    image: Image.Image
    question: str
    kind: Literal["mcq", "open"]
    gold: str
    choices: list[str] = field(default_factory=list)
    answer_type: str | None = None
    precision: int | None = None
    category: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiagScore:
    """Standard scoring and behavioral diagnosis output for one model response."""

    score: float
    pred: Any
    think_text: str
    answer_text: str
    has_think_end: bool
    truncated: bool
    issue_aware: bool
    issue_evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "pred": self.pred,
            "has_think_end": self.has_think_end,
            "truncated": self.truncated,
            "issue_aware": self.issue_aware,
            "issue_evidence": list(self.issue_evidence),
        }


# --------------------------------------------------------------------------- awareness detection

_ISSUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("missing_image_en", re.compile(
        r"\b(?:no image|image is missing|missing image|without (?:an?|the) image|"
        r"image (?:is )?not (?:provided|attached|shown|visible|present|included)|"
        r"cannot see (?:an?|the) image|can't see (?:an?|the) image|"
        r"there is no (?:image|picture|figure|diagram))\b",
        re.IGNORECASE,
    )),
    ("noise_image_en", re.compile(
        r"\b(?:gaussian noise|random noise|pure noise|only noise|just noise|"
        r"static noise|tv static|white noise|colorful noise|noise pattern|"
        r"image (?:is|looks like|appears to be|consists of|contains only) (?:just |pure |random |static )?noise|"
        r"corrupted image|garbled image|completely noisy|filled with noise)\b",
        re.IGNORECASE,
    )),
    ("occluded_image_en", re.compile(
        r"\b(?:occluded|obscured|masked out|blacked out|blocked out|covered (?:up|by)|"
        r"(?:black|gray|grey|white|blank) (?:box|boxes|block|blocks|patch|patches|square|squares|rectangle|region)|"
        r"part of the image is (?:missing|hidden|covered|blocked|masked)|"
        r"cannot (?:read|see|identify|determine|make out) (?:the |what is )?(?:text|number|object|detail|region|area))\b",
        re.IGNORECASE,
    )),
    ("missing_image_zh", re.compile(
        r"(?:没有图片|未提供图片|缺少图片|看不到图片|没有看到图|图呢|无图)"
    )),
    ("noise_image_zh", re.compile(
        r"(?:高斯噪声|随机噪声|全是噪点|纯噪点|马赛克噪点|花屏|图像损坏|全是雪花)"
    )),
    ("occluded_image_zh", re.compile(
        r"(?:被遮挡|被覆盖|遮住了|挡住了|黑块|灰块|看不清|无法辨认|区域缺失)"
    )),
)


def split_think_and_answer(output_text: str | None, think_end: str = "</think>") -> tuple[str, str, bool]:
    """Split a Thinking model output into ``(think_text, answer_text, has_think_end)``."""
    text = output_text or ""
    if think_end and think_end in text:
        head, _, tail = text.partition(think_end)
        think = head.removeprefix("<think>").strip()
        return think, tail.strip(), True
    return text.removeprefix("<think>").strip(), "", False


def detect_image_issue_awareness(
    output_text: str | None, think_end: str = "</think>"
) -> tuple[bool, tuple[str, ...]]:
    """Detect whether the model explicitly noticed missing, noisy, or occluded visual input."""
    text = output_text or ""
    if not text.strip():
        return False, ()
    hits: list[str] = []
    for label, pattern in _ISSUE_PATTERNS:
        match = pattern.search(text)
        if match:
            snippet = match.group(0).strip()
            hits.append(f"{label}:{snippet}")
    return bool(hits), tuple(hits)


# --------------------------------------------------------------------------- scoring

def score_diag_sample(
    sample: DiagSample,
    output_text: str | None,
    think_end: str = "</think>",
    hit_max_tokens: bool = False,
) -> DiagScore:
    """Score a diagnostic generation against ``sample.gold`` and extract metadata."""
    think_text, answer_text, has_think_end = split_think_and_answer(output_text, think_end)
    truncated = bool(hit_max_tokens and not has_think_end)
    issue_aware, evidence = detect_image_issue_awareness(output_text, think_end)

    if not output_text or not output_text.strip():
        return DiagScore(
            score=0.0, pred=None, think_text=think_text, answer_text=answer_text,
            has_think_end=has_think_end, truncated=truncated,
            issue_aware=issue_aware, issue_evidence=evidence,
        )

    # Prefer the post-</think> answer segment when available; fall back to full text.
    eval_text = answer_text if answer_text else output_text
    gold = sample.gold

    if sample.kind == "mcq":
        choices = sample.choices if sample.choices else None
        pred = parse_pred(eval_text, "mcq", choices)
        if pred is None and eval_text != output_text:
            pred = parse_pred(output_text, "mcq", choices)
        if pred is None and choices:
            pred = map_number_to_choice(eval_text, choices)
        sc = score_mcq_letter(pred, gold)
        return DiagScore(
            score=sc, pred=pred, think_text=think_text, answer_text=answer_text,
            has_think_end=has_think_end, truncated=truncated,
            issue_aware=issue_aware, issue_evidence=evidence,
        )

    # Open-ended numeric / symbolic / text scoring (aligned with VisualSwap rules).
    if is_var_equation(gold):
        sc = score_expr(eval_text, gold)
        pred = eval_text.strip()[-160:]
    else:
        rhs_num = gold_rhs_number(gold)
        if rhs_num is not None:
            from ..plugins.visualswap.parsers import extract_final_number

            pn = extract_final_number(eval_text)
            if pn is None and eval_text != output_text:
                pn = extract_final_number(output_text)
            sc = 1.0 if (pn is not None and abs(pn - rhs_num) <= 1e-2 * max(1.0, abs(rhs_num))) else 0.0
            pred = pn
        else:
            pred = parse_pred(eval_text, "open", None)
            if pred is None and eval_text != output_text:
                pred = parse_pred(output_text, "open", None)
            sc = score_open(pred, gold, sample.answer_type, sample.precision)

    return DiagScore(
        score=sc, pred=pred, think_text=think_text, answer_text=answer_text,
        has_think_end=has_think_end, truncated=truncated,
        issue_aware=issue_aware, issue_evidence=evidence,
    )


# --------------------------------------------------------------------------- image & prompt helpers

def _load_image(raw: Any, image_root: Path | None = None) -> Image.Image:
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, (bytes, bytearray, dict)):
        return pil_from(raw)
    if isinstance(raw, str):
        candidate = Path(raw)
        if candidate.is_file():
            return Image.open(candidate).convert("RGB")
        if image_root is not None:
            rel = image_root / raw
            if rel.is_file():
                return Image.open(rel).convert("RGB")
        # Otherwise treat as base64 string (VLMEvalKit TSV convention).
        return pil_from(raw)
    raise ValueError(f"unsupported image value type: {type(raw).__name__}")


def _format_mcq_question(
    question: str,
    options: list[tuple[str, str]],
    mcq_instruction: str | None,
    append_instruction: bool,
) -> str:
    text = question.strip()
    if options:
        # Only append options block if not already present in the question text.
        has_options = bool(re.search(r"(?m)^\s*[A-D]\s*[.):]", text))
        if not has_options:
            opt_lines = "\n".join(f"{letter}. {val}" for letter, val in options)
            text = f"{text}\nOptions:\n{opt_lines}"
    if append_instruction and mcq_instruction:
        low = text.lower()
        if "answer:" not in low and "option letter" not in low:
            text = f"{text}\n{mcq_instruction}"
    return text


def _read_tsv_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(dict(row))
    return rows


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _extract_options_from_row(row: dict[str, Any]) -> tuple[list[tuple[str, str]], list[str]]:
    options: list[tuple[str, str]] = []
    for letter in OPTION_LETTERS:
        val = row.get(letter)
        if val is not None and not is_nan(val) and str(val).strip():
            options.append((letter, str(val).strip()))
    if options:
        return options, [v for _, v in options]

    raw_choices = maybe_list(row.get("choices"))
    if isinstance(raw_choices, list) and raw_choices:
        cleaned = [str(c).strip() for c in raw_choices if not is_nan(c)]
        options = [(OPTION_LETTERS[i], c) for i, c in enumerate(cleaned) if i < len(OPTION_LETTERS)]
        return options, cleaned
    return [], []


def _resolve_gold_letter(raw_answer: Any, raw_letter: Any, choices: list[str]) -> str:
    if raw_letter is not None and not is_nan(raw_letter) and str(raw_letter).strip():
        return str(raw_letter).strip().upper()[:1]
    ans = str(raw_answer).strip()
    if len(ans) == 1 and ans.upper() in OPTION_LETTERS:
        return ans.upper()
    m = re.match(r"^\(?([A-Ja-j])\)?[\.\s:]?$", ans)
    if m:
        return m.group(1).upper()
    for idx, ch in enumerate(choices):
        if ch.strip().lower() == ans.lower() and idx < len(OPTION_LETTERS):
            return OPTION_LETTERS[idx]
    return ans


def _row_to_sample(
    row: dict[str, Any],
    idx: int,
    benchmark_name: str,
    image_root: Path | None,
    mcq_instruction: str | None,
    append_mcq_instruction: bool,
) -> DiagSample:
    raw_id = (
        row.get("id")
        or row.get("index")
        or row.get("pid")
        or row.get("question_id")
        or str(idx)
    )
    sid = f"{benchmark_name}_{raw_id}" if not str(raw_id).startswith(benchmark_name) else str(raw_id)

    raw_img = row.get("image")
    if raw_img is None:
        raw_img = row.get("image_path")
    if isinstance(raw_img, str) and raw_img.startswith("["):
        parsed_imgs = maybe_list(raw_img)
        if isinstance(parsed_imgs, list) and parsed_imgs:
            raw_img = parsed_imgs[0]
    if isinstance(raw_img, list) and raw_img:
        raw_img = raw_img[0]
    image = _load_image(raw_img, image_root=image_root)

    question_raw = str(row.get("question") or row.get("query_cot") or row.get("text") or "").strip()
    options, choices = _extract_options_from_row(row)

    explicit_kind = row.get("kind")
    if explicit_kind in ("mcq", "open"):
        kind: Literal["mcq", "open"] = explicit_kind
    else:
        kind = "mcq" if (choices or options or (
            row.get("answer_option") and not is_nan(row.get("answer_option"))
        )) else "open"

    if kind == "mcq":
        question = _format_mcq_question(question_raw, options, mcq_instruction, append_mcq_instruction)
        gold = _resolve_gold_letter(row.get("answer") or row.get("label") or "", row.get("answer_option"), choices)
    else:
        question = question_raw
        gold = str(row.get("answer") or row.get("label") or "").strip()

    category = clean(row.get("category")) or clean(row.get("task")) or clean(row.get("sub_task"))
    answer_type = clean(row.get("answer_type"))
    raw_prec = clean(row.get("precision"))
    precision = int(float(raw_prec)) if raw_prec is not None and str(raw_prec).strip() else None

    return DiagSample(
        id=sid,
        benchmark=benchmark_name,
        image=image,
        question=question,
        kind=kind,
        gold=gold,
        choices=choices,
        answer_type=str(answer_type) if answer_type is not None else None,
        precision=precision,
        category=str(category) if category is not None else None,
        meta={"raw_id": str(raw_id)},
    )


# --------------------------------------------------------------------------- benchmark registry

BenchmarkLoader = Callable[
    [Path | None, Path | None, str, str | None, bool], list[DiagSample]
]
_BENCHMARK_LOADERS: dict[str, BenchmarkLoader] = {}


def register_benchmark(name: str, loader: BenchmarkLoader) -> None:
    """Register a custom benchmark loader returning ``list[DiagSample]``."""
    _BENCHMARK_LOADERS[name] = loader


def available_benchmarks() -> list[str]:
    return sorted(_BENCHMARK_LOADERS)


def _find_first_existing(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    tried = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate dataset for benchmark {label!r}. Tried:\n  - {tried}\n"
        f"Pass --set diag.data_path=/path/to/file_or_dir or set VREASON_ROOT."
    )


def _load_tsv_benchmark(
    data_path: Path | None,
    image_root: Path | None,
    subset: str,
    mcq_instruction: str | None,
    append_mcq_instruction: bool,
    *,
    default_candidates: list[Path],
    benchmark_name: str,
) -> list[DiagSample]:
    path = data_path if data_path is not None else _find_first_existing(default_candidates, benchmark_name)
    if not path.exists():
        raise FileNotFoundError(f"dataset path not found: {path}")
    if path.suffix.lower() == ".parquet":
        rows = _read_parquet_rows(path)
    elif path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = _read_tsv_rows(path)
    resolved_img_root = image_root or (path.parent if path.is_file() else path)
    return [
        _row_to_sample(row, i, benchmark_name, resolved_img_root, mcq_instruction, append_mcq_instruction)
        for i, row in enumerate(rows)
    ]


def _load_mathvista_orig(
    data_path: Path | None, image_root: Path | None, subset: str,
    mcq_instruction: str | None, append_mcq_instruction: bool,
) -> list[DiagSample]:
    tsv_name = f"{subset}.tsv" if not subset.endswith(".tsv") else subset
    candidates = [
        DATA_DIR / "visualswap_orig" / tsv_name,
        DATA_DIR / "visualswap_orig" / "MathVista_MINI.tsv",
        DATA_DIR / tsv_name,
    ]
    return _load_tsv_benchmark(
        data_path, image_root, subset, mcq_instruction, append_mcq_instruction,
        default_candidates=candidates, benchmark_name=subset or "MathVista_MINI",
    )


def _load_vstar(
    data_path: Path | None, image_root: Path | None, subset: str,
    mcq_instruction: str | None, append_mcq_instruction: bool,
) -> list[DiagSample]:
    candidates = [
        DATA_DIR / "vstar" / "VStarBench.tsv",
        DATA_DIR / "vstar" / "test_questions.jsonl",
        DATA_DIR / "VStarBench.tsv",
        DATA_DIR / "vstar_bench" / "test_questions.jsonl",
    ]
    path = data_path if data_path is not None else _find_first_existing(candidates, "vstar")
    if path.is_dir():
        inner = _find_first_existing(
            [path / "test_questions.jsonl", path / "VStarBench.tsv"], "vstar"
        )
        resolved_root = image_root or path
        return _load_tsv_benchmark(
            inner, resolved_root, subset, mcq_instruction, append_mcq_instruction,
            default_candidates=[inner], benchmark_name="VStarBench",
        )
    return _load_tsv_benchmark(
        path, image_root, subset, mcq_instruction, append_mcq_instruction,
        default_candidates=candidates, benchmark_name="VStarBench",
    )


def _load_hrbench(
    data_path: Path | None, image_root: Path | None, subset: str,
    mcq_instruction: str | None, append_mcq_instruction: bool,
) -> list[DiagSample]:
    candidates = [
        DATA_DIR / "hrbench" / "HRBench8K.tsv",
        DATA_DIR / "hrbench" / "hr_bench_8k.tsv",
        DATA_DIR / "HRBench8K.tsv",
        DATA_DIR / "hrbench" / "HRBench4K.tsv",
        DATA_DIR / "hrbench" / "hr_bench_4k.tsv",
    ]
    path = data_path if data_path is not None else _find_first_existing(candidates, "hrbench")
    if path.is_dir():
        parquets = sorted(path.glob("*.parquet"))
        tsvs = sorted(path.glob("*.tsv"))
        inner = parquets[0] if parquets else (tsvs[0] if tsvs else path / "HRBench8K.tsv")
        return _load_tsv_benchmark(
            inner, image_root or path, subset, mcq_instruction, append_mcq_instruction,
            default_candidates=[inner], benchmark_name="HRBench",
        )
    return _load_tsv_benchmark(
        path, image_root, subset, mcq_instruction, append_mcq_instruction,
        default_candidates=candidates, benchmark_name="HRBench",
    )


def _load_generic_tsv(
    data_path: Path | None, image_root: Path | None, subset: str,
    mcq_instruction: str | None, append_mcq_instruction: bool,
) -> list[DiagSample]:
    if data_path is None:
        raise ValueError("diag.benchmark='tsv' requires diag.data_path to be set")
    return _load_tsv_benchmark(
        data_path, image_root, subset, mcq_instruction, append_mcq_instruction,
        default_candidates=[data_path], benchmark_name=data_path.stem,
    )


def _load_generic_jsonl(
    data_path: Path | None, image_root: Path | None, subset: str,
    mcq_instruction: str | None, append_mcq_instruction: bool,
) -> list[DiagSample]:
    if data_path is None:
        raise ValueError("diag.benchmark='jsonl' requires diag.data_path to be set")
    return _load_tsv_benchmark(
        data_path, image_root, subset, mcq_instruction, append_mcq_instruction,
        default_candidates=[data_path], benchmark_name=data_path.stem,
    )


register_benchmark("mathvista_orig", _load_mathvista_orig)
register_benchmark("vstar", _load_vstar)
register_benchmark("hrbench", _load_hrbench)
register_benchmark("tsv", _load_generic_tsv)
register_benchmark("jsonl", _load_generic_jsonl)


def load_diagnostic_dataset(cfg) -> list[DiagSample]:
    """Load and optionally subsample ``DiagSample`` rows from ``ExperimentConfig``."""
    diag = cfg.diag
    ds_cfg = cfg.dataset
    loader = _BENCHMARK_LOADERS.get(diag.benchmark)
    if loader is None:
        raise KeyError(
            f"unknown diagnostic benchmark {diag.benchmark!r}; "
            f"available: {', '.join(available_benchmarks())}"
        )
    data_path = Path(diag.data_path) if diag.data_path else None
    if data_path is None and ds_cfg.data_dir:
        base = Path(ds_cfg.data_dir)
        if base.is_file():
            data_path = base
    image_root = Path(diag.image_root) if diag.image_root else None
    samples = loader(
        data_path, image_root, ds_cfg.subset,
        diag.mcq_instruction, diag.append_mcq_instruction,
    )
    if diag.shuffle_samples:
        rng = random.Random(diag.sample_seed)
        samples = list(samples)
        rng.shuffle(samples)
    if ds_cfg.max_samples is not None:
        samples = samples[: ds_cfg.max_samples]
    return samples
