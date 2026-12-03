"""Statistics shared by the analysis modules.

scipy is optional at runtime: the exact binomial (McNemar) test is available
as a pure-Python fallback, while t-tests degrade to ``nan`` without scipy.
"""

from __future__ import annotations

import math
import random

import numpy as np

try:  # pragma: no cover - depends on the environment
    from scipy.stats import binomtest as _binomtest
    from scipy.stats import ttest_ind as _ttest_ind
    from scipy.stats import ttest_rel as _ttest_rel
except ImportError:  # pragma: no cover
    _binomtest = None
    _ttest_ind = None
    _ttest_rel = None


def _binom_p(k: int, n: int) -> float:
    if n == 0:
        return float("nan")
    if _binomtest is not None:
        return float(_binomtest(k, n, 0.5).pvalue)
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


def _two_sided_normal(t: float) -> float:
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def _paired_t(a, b) -> tuple[float, float]:
    if _ttest_rel is not None:
        t, p = _ttest_rel(a, b)
        return float(t), float(p)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return float("nan"), float("nan")
    t = float(d.mean() / se)
    return t, _two_sided_normal(t)


def _welch_t(a, b) -> tuple[float, float]:
    if _ttest_ind is not None:
        t, p = _ttest_ind(a, b, equal_var=False)
        return float(t), float(p)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return float("nan"), float("nan")
    t = float((a.mean() - b.mean()) / se)
    return t, _two_sided_normal(t)


def mean(values) -> float:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def sem(values) -> float:
    values = [v for v in values if v is not None]
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    ids = sorted(set(a) & set(b))
    n01 = sum(a[i] == 0 and b[i] == 1 for i in ids)
    n10 = sum(a[i] == 1 and b[i] == 0 for i in ids)
    p = _binom_p(n01, n01 + n10) if n01 + n10 else float("nan")
    return n01, n10, p


def bootstrap_delta_ci(pairs, n_boot: int = 2000, seed: int = 0):
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(pairs)
    vals = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            b, p = pairs[rng.randrange(n)]
            s += b - p
        vals.append(s / n)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def slope(y) -> float:
    if len(y) < 2:
        return float("nan")
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def mean_sem(values) -> tuple[float, float]:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return float(arr.mean()), se


def paired_diff(a, b, label: str) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    if len(d) < 2:
        return {"label": label, "n": len(d),
                "mean": float(np.mean(d)) if len(d) else float("nan")}
    _, p = _paired_t(a, b)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {
        "label": label,
        "n": len(d),
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
        "p": float(p),
    }


def ind_diff(a, b) -> float:
    if len(a) > 1 and len(b) > 1:
        _, p = _welch_t(a, b)
        return p
    return float("nan")


def same_pred(a, b) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        try:
            return abs(float(a) - float(b)) <= 1e-3 * max(1.0, abs(float(b)))
        except (TypeError, ValueError):
            return False
    return str(a).strip().lower() == str(b).strip().lower()
