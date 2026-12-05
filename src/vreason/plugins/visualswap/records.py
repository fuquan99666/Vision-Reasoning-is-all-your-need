"""VisualSwap result layout and sample selection over saved generations."""

from __future__ import annotations

from pathlib import Path

from ...core.records import StageRecord, load_records
from ...paths import RESULTS_DIR


def results_dir(
    model_name: str,
    root: str | Path | None = None,
    subset: str = "MathVista_MINI",
    prefer_rescored: bool = True,
) -> Path:
    root = Path(root) if root else RESULTS_DIR
    rescored = root / "visualswap_rescored" / model_name
    raw = root / "visualswap" / model_name
    if (prefer_rescored and rescored.exists()
            and any(rescored.glob(f"{subset}_exp*.jsonl"))):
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
