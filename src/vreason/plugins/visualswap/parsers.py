"""Answer parsing shared by every benchmark.

The rule-based parsers deliberately mirror the original reproduction: exact
option letters first, then numeric tolerance, then normalized text.
"""

from __future__ import annotations

import re
from typing import Any

LETTER = r"(?<![A-Za-z0-9])\(?([A-H])\)?(?![A-Za-z0-9])"


def norm_text(s: Any) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;,")


def to_numbers(s: Any) -> list[float]:
    s = str(s).replace(",", "").replace("$", "")
    s = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", s)
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]


def to_number(s: Any) -> float | None:
    nums = to_numbers(s)
    return nums[0] if nums else None


def extract_answer_line(text: str) -> str | None:
    patterns = [
        r"\\boxed\{([^}]*)\}",
        r"(?:final\s+)?answer\s*(?:is|:)\s*(.+?)(?:\n|$)",
        r"(?:answer|choice)\s+should\s+be\s*(.+?)(?:\n|$)",
        r"(?:the\s+)?(?:correct|best)\s+(?:answer|choice|option)\s*(?:is|:)\s*(.+?)(?:\n|$)",
    ]
    for pat in patterns:
        ms = re.findall(pat, text, flags=re.IGNORECASE | re.DOTALL)
        if ms:
            return ms[-1].strip().strip("*").strip()
    return None


def extract_final_letter(text: str) -> str | None:
    line = extract_answer_line(text) or ""
    m = re.findall(LETTER, line)
    if m:
        return m[-1].upper()
    for pat in [
        r"answer\s*(?:is|:)\s*[:\*\s]*\(?([A-H])\)?(?![A-Za-z0-9])",
        r"\\boxed\{\s*\(?([A-H])\)?\s*\}",
    ]:
        m = re.findall(pat, text)
        if m:
            return m[-1].upper()
    tail = text.strip()[-300:]
    m = re.findall(LETTER, tail)
    if m:
        return m[-1].upper()
    end = text.strip()[-80:]
    m = re.findall(r"\(([a-h])\)", end)
    if m:
        return m[-1].upper()
    head = text.strip()[:100]
    m = re.findall(LETTER, head)
    if m:
        return m[0].upper()
    return None


def extract_final_number(text: str) -> float | None:
    line = extract_answer_line(text)
    if line:
        nums = to_numbers(line)
        if nums:
            return nums[-1]
    lines = [l for l in text.strip().splitlines() if l.strip()]
    for l in reversed(lines[-6:]):
        nums = to_numbers(l)
        if nums:
            return nums[-1]
    nums = to_numbers(text)
    return nums[-1] if nums else None


def parse_pred(text: str, kind: str, choices: list[str] | None = None):
    """Return an option letter for MCQ, else a number / answer-line string."""
    if kind == "mcq":
        letter = extract_final_letter(text)
        if letter:
            return letter
        if choices:
            low = norm_text(text)
            hits = [
                (low.rfind(norm_text(c)), chr(65 + i))
                for i, c in enumerate(choices)
                if norm_text(c) and norm_text(c) in low
            ]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                return max(hits)[1]
        return None
    num = extract_final_number(text)
    if num is not None:
        return num
    return extract_answer_line(text)


def extract_option(text: str) -> str | None:
    """Spatial benchmarks use A-D options."""
    matches = re.findall(r"answer\s*(?:is|:)\s*\(?([A-D])\)?(?![A-Za-z0-9])", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    tail = text.strip()[-400:]
    matches = re.findall(r"(?<![A-Za-z0-9])\(?([A-D])\)?(?![A-Za-z0-9])", tail)
    if matches:
        return matches[-1].upper()
    head = text.strip()[:200]
    matches = re.findall(r"^\s*\(?([A-D])\)?(?![A-Za-z0-9])", head)
    if matches:
        return matches[0].upper()
    return None


def extract_number(text: str) -> str | None:
    matches = re.findall(r"answer\s*(?:is|:)\s*([-+]?\d*\.?\d+)", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1]
    matches = re.findall(r"[-+]?\d*\.?\d+", text)
    if matches:
        return matches[-1]
    return None


def fuzzy_matching(pred: str) -> str:
    return pred.split(" ")[0].rstrip(".").strip()


def mean_relative_accuracy(
    pred: float | None, target: float, start: float = 0.5, end: float = 0.95, interval: float = 0.05
) -> float:
    """VSI-Bench MRA, matching ``np.linspace(start, end, (end-start)/interval + 2)``."""
    if pred is None or target == 0:
        return 0.0
    abs_dist_norm = abs(pred - target) / abs(target)
    num_pts = int((end - start) / interval + 2)
    if num_pts <= 1:
        return 0.0
    step = (end - start) / (num_pts - 1)
    conf = [start + i * step for i in range(num_pts)]
    return float(sum(abs_dist_norm <= 1 - c for c in conf) / len(conf))
