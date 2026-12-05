"""VisualSwap scoring and the answer rules it shares across subsets.

exp1/exp3 are scored against the original answer, exp2 against the modified
answer. The numeric / expression helpers mirror the original reproduction.
"""

from __future__ import annotations

import re
from typing import Any

from .parsers import extract_final_number, parse_pred, to_number


def score_mcq_letter(pred: Any, gold: Any) -> float:
    if pred is None or gold is None:
        return 0.0
    return 1.0 if str(pred).strip().upper()[:1] == str(gold).strip().upper()[:1] else 0.0


def score_open(pred: Any, gold: Any, answer_type: str | None = None,
               precision: Any = None) -> float:
    if pred is None:
        return 0.0
    if answer_type in (None, "integer", "float"):
        gtn = to_number(gold)
        pn = pred if isinstance(pred, (int, float)) else to_number(pred)
        if gtn is not None and pn is not None:
            if precision and int(precision) > 0:
                return 1.0 if round(pn, int(precision)) == round(gtn, int(precision)) else 0.0
            return 1.0 if abs(pn - gtn) <= 1e-4 * max(1.0, abs(gtn)) else 0.0
    return 1.0 if str(pred).strip().lower() == str(gold).strip().lower() else 0.0


def norm_expr(s: Any) -> str:
    s = str(s).lower()
    s = s.replace("²", "^2").replace("³", "^3").replace("−", "-").replace("×", "*")
    s = re.sub(r"\\(?:mathrm|text)\{([^}]*)\}", r"\1", s)
    s = (s.replace("$", "").replace("\\,", "").replace("\\!", "")
          .replace("\\left", "").replace("\\right", ""))
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\s+", "", s)
    return s.strip(".,;")


def is_var_equation(gold: Any) -> bool:
    if "=" not in str(gold):
        return False
    lhs = str(gold).split("=", 1)[0]
    return bool(re.search(r"[xy]", lhs, re.IGNORECASE)) or bool(re.search(r"[fg]\(", lhs, re.IGNORECASE))


def gold_rhs_number(gold: Any) -> float | None:
    if "=" not in str(gold) or is_var_equation(gold):
        return None
    rhs = str(gold).split("=")[-1]
    if re.search(r"[a-zA-Z]", rhs):
        return None
    return to_number(rhs)


def score_expr(text: str, gold: Any) -> float:
    g = norm_expr(gold)
    o = norm_expr(text)
    if g and g in o:
        return 1.0
    if "=" in g:
        rhs = g.split("=", 1)[1]
        if rhs and re.search(r"[a-z]", rhs) and rhs in o:
            return 1.0
    return 0.0


def map_number_to_choice(text: str, choices: list[str] | None) -> str | None:
    num = extract_final_number(text)
    if num is None or not choices:
        return None
    hits = []
    for j, c in enumerate(choices):
        cn = to_number(c)
        if cn is not None and abs(cn - num) <= 1e-4 * max(1.0, abs(cn)):
            hits.append(chr(65 + j))
    return hits[0] if len(hits) == 1 else None


def score_sample(sample: dict, text: str | None, which: str) -> tuple[float, Any]:
    """``which`` in {'exp1','exp2','exp3'}; exp2 uses the modified answer."""
    if text is None:
        return 0.0, None
    kind = sample["kind"]
    if which == "exp2":
        choices = sample.get("choices_m") or sample.get("choices")
        gold = sample["gold_m"]
        gold_letter = sample.get("gold_m_letter")
    else:
        choices = sample.get("choices")
        gold = sample["gold_o"]
        gold_letter = sample.get("gold_o_letter")

    if kind == "mcq":
        pred = parse_pred(text, "mcq", choices if choices else None)
        if pred is None and choices:
            pred = map_number_to_choice(text, choices)
        return score_mcq_letter(pred, gold_letter or gold), pred

    if is_var_equation(gold):
        return score_expr(text, gold), text.strip()[-160:]
    rhs_num = gold_rhs_number(gold)
    if rhs_num is not None:
        pn = extract_final_number(text)
        ok = pn is not None and abs(pn - rhs_num) <= 1e-2 * max(1.0, abs(rhs_num))
        return (1.0 if ok else 0.0), pn
    pred = parse_pred(text, "open", None)
    return score_open(pred, gold, sample.get("answer_type"), sample.get("precision")), pred
