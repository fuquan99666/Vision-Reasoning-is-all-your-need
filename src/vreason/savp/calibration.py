"""Self-calibrating online entropy tracker, phrase extractor, and H1 ROC calibrator.

Replaces hand-picked absolute thresholds with sample-adaptive statistics:
  1. Per-sample warmup median & MAD (``warmup_tokens``) establishes baseline
     entropy scale (mu_0, sigma_0); non-spike steps update causal EMA (mu_t, sigma_t).
  2. Early </think> stop compares recent mean entropy against
     ``max(gamma_stop * mu_0, H_singleton(apcd_beta))``, where ``H_singleton`` is
     the binary entropy at the VCD singleton probability ``p* = 1 / (1 + beta)``.
  3. Trigger gate fires on relative Z-score spikes ``z_t > z_trig`` or reflection/visual
     cues while respecting cooldown ``min_trigger_gap`` and budget ``max_reflections``.
  4. Offline H1 calibrator computes AUROC and Youden's J optimal split on held-out
     baseline Thinking/Instruct records without peeking at the evaluation set.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import SavpConfig

# --------------------------------------------------------------------------- Lexical cues & boundaries

_REFLECTION_RE = re.compile(
    r"(?:\b(?:wait|actually|hold on|let me check|let's check|let me re-examine|"
    r"let me look|double check|on second thought|re-check)\b"
    r"|(?:等等|不对|让我再看|重新检查))",
    re.IGNORECASE,
)

_VISUAL_CUE_RE = re.compile(
    r"(?:\b(?:in the image|in the figure|in the picture|in the photo|on the left|"
    r"on the right|at the top|at the bottom|in the background|in the foreground|"
    r"zoom|label|sign|color|colour|arrow|corner|next to|beside|above|below|under|"
    r"behind|in front of|holding|wearing|standing|sitting|pointing)\b"
    r"|(?:图中|图片中|左侧|右侧|上方|下方|颜色|箭头|角落|背景|前景|旁边))",
    re.IGNORECASE,
)

_LATEX_RE = re.compile(r"\$[^$]*\$|\\[a-zA-Z]+(?:\{[^}]*\})*")
_STRIP_FILLER_RE = re.compile(
    r"^(?:wait|actually|hold on|hmm|so|well|okay|ok|now|then|let me check|"
    r"let's check|let me look(?: again)?|let me see|let's see|therefore|thus|"
    r"however|on second thought)[,\s:;-]*",
    re.IGNORECASE,
)
_OPT_TAIL_RE = re.compile(
    r"(?:\nOptions:.*|\nAnswer the following.*|last line write.*)$",
    re.IGNORECASE | re.DOTALL,
)
_NP_CHUNK_RE = re.compile(
    r"(?:(?:the|a|an|this|that|these|those|left|right|top|bottom|upper|lower|"
    r"small|large|tiny|red|blue|green|yellow|black|white|orange|purple|pink|"
    r"brown|gray|grey|wooden|metal|bright|dark)\s+)*"
    r"[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[a-zA-Z][a-zA-Z0-9_-]*){0,2}"
)

_STOP_NOUNS = frozenset({
    "wait", "actually", "check", "image", "figure", "picture", "photo",
    "question", "answer", "option", "options", "choice", "choices", "letter",
    "step", "steps", "value", "values", "number", "numbers", "equation",
    "formula", "expression", "result", "sum", "total", "difference", "product",
    "ratio", "percent", "percentage", "calculate", "calculation", "solve",
    "find", "determine", "compute", "evaluate", "therefore", "thus", "hence",
    "because", "since", "however", "although", "given", "let", "assume",
    "suppose", "true", "false", "correct", "incorrect", "wrong", "right",
    "left", "top", "bottom", "side", "part", "one", "two", "three", "four",
    "five", "first", "second", "third", "final", "conclusion", "statement",
    "condition", "problem", "solution", "following", "which", "what", "where",
    "when", "how", "many", "much", "does", "there", "here", "this", "that",
    "these", "those", "they", "them", "from", "with", "into", "about", "need",
    "look", "looks", "looking", "see", "seen", "shows", "shown", "seems",
    "appears", "mean", "means", "equals", "equal", "greater", "less", "than",
})

_CONCRETE_STOP_SINGLETONS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "as",
})


def has_reflection_cue(text: str) -> bool:
    return bool(_REFLECTION_RE.search(text))


def has_visual_cue(text: str) -> bool:
    return bool(_VISUAL_CUE_RE.search(text))


def is_paragraph_boundary(recent_text: str) -> bool:
    return recent_text.endswith("\n\n") or recent_text.endswith("\r\n\r\n")


def is_sentence_boundary(recent_text: str) -> bool:
    """True at clean newline or sentence-ending punctuation followed by whitespace (never 3.14)."""
    if not recent_text:
        return False
    if recent_text.endswith("\n"):
        return True
    if len(recent_text) >= 2 and recent_text[-1] in (" ", "\t"):
        prev = recent_text[-2]
        if prev in (".", "?", "!", "。", "？", "！"):
            # Avoid splitting abbreviations / decimals like "3. " or "Mr. "
            if prev == "." and len(recent_text) >= 3 and recent_text[-3].isdigit():
                return False
            return True
    return False


def vcd_singleton_entropy_bound(apcd_beta: float) -> float:
    """Binary entropy H(p*) at the VCD singleton threshold p* = 1 / (1 + beta).

    Derived directly from the VCD Adaptive Plausibility Constraint (beta=0.1 -> ~0.3046 nats),
    avoiding an arbitrary heuristic stopping constant.
    """
    if apcd_beta <= 0.0:
        return 0.0
    p_star = 1.0 / (1.0 + float(apcd_beta))
    p_star = min(max(p_star, 1e-6), 1.0 - 1e-6)
    return float(-(p_star * math.log(p_star) + (1.0 - p_star) * math.log(1.0 - p_star)))


# --------------------------------------------------------------------------- Visual phrase extractor

def _clean_text_for_phrases(raw: str) -> str:
    txt = raw.replace("<think>", " ").replace("</think>", " ")
    txt = _OPT_TAIL_RE.sub("", txt)
    txt = _LATEX_RE.sub(" ", txt)
    # Remove isolated numeric tokens / arithmetic operators
    txt = re.sub(r"\b\d+(?:\.\d+)?\b", " ", txt)
    txt = re.sub(r"[=+\-*/^<>(){}\[\]|]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def extract_visual_subqueries(
    recent_think: str,
    question: str = "",
    *,
    is_pre_cot: bool = False,
    max_phrases: int = 3,
) -> list[str]:
    """Extract clean visual entity/attribute noun phrases without calling an LLM.

    - During ``is_pre_cot=True``: extracts target object/attribute phrases from ``question``
      (falling back to the cleaned question string when short).
    - During Mid-CoT (``is_pre_cot=False``): inspects ``recent_think`` (last 1-2 sentences).
      Pure algebra/arithmetic reasoning yields ``[]`` so the runtime skips external detection
      on math-only steps.
    """
    source_text = question if is_pre_cot else recent_think
    # Keep last 2 sentences for mid-CoT so old entities aren't re-queried endlessly.
    if not is_pre_cot:
        parts = [p.strip() for p in re.split(r"(?<=[.!?\n])\s+", source_text) if p.strip()]
        source_text = " ".join(parts[-2:]) if parts else source_text

    cleaned = _clean_text_for_phrases(source_text)
    if not cleaned:
        return []

    # Strip leading conversational reflection filler.
    for _ in range(3):
        nxt = _STRIP_FILLER_RE.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt

    candidates: list[str] = []
    # Prefer noun phrases introduced by visual spatial/attribute prepositions or "what <noun>".
    anchored = re.findall(
        r"(?:color of|number of|count of|next to|beside|behind|in front of|on top of|"
        r"above|below|under|near|holding|wearing|showing|the|a|an)\s+"
        r"([a-zA-Z][a-zA-Z0-9_-]*(?:\s+[a-zA-Z][a-zA-Z0-9_-]*){0,2})",
        cleaned,
        flags=re.IGNORECASE,
    )
    raw_spans = anchored if anchored else _NP_CHUNK_RE.findall(cleaned)

    seen: set[str] = set()
    for span in raw_spans:
        words = [w.lower() for w in span.strip().split() if w.strip()]
        while words and words[0] in _CONCRETE_STOP_SINGLETONS:
            words.pop(0)
        while words and words[-1] in _CONCRETE_STOP_SINGLETONS:
            words.pop()
        if not words:
            continue
        # Reject spans made solely of abstract reasoning/stop nouns.
        meaningful = [w for w in words if w not in _STOP_NOUNS and len(w) >= 2]
        if not meaningful:
            continue
        phrase = " ".join(words)
        if phrase not in seen:
            seen.add(phrase)
            candidates.append(phrase)
        if len(candidates) >= max_phrases:
            break

    if not candidates and is_pre_cot:
        # Fallback for short concise VQA questions like "What is on the table?"
        fallback_words = [
            w.lower()
            for w in re.findall(r"[a-zA-Z]{3,}", cleaned)
            if w.lower() not in _STOP_NOUNS and w.lower() not in _CONCRETE_STOP_SINGLETONS
        ]
        if fallback_words:
            candidates.append(" ".join(fallback_words[:4]))

    return candidates[:max_phrases]


# --------------------------------------------------------------------------- Online Entropy Tracker

@dataclass
class EntropyObservation:
    entropy: float
    z_score: float
    mu: float
    sigma: float
    warmed_up: bool


class OnlineEntropyTracker:
    """Causal per-sample predictive entropy normalizer and gate evaluator."""

    def __init__(self, cfg: SavpConfig) -> None:
        self.cfg = cfg
        self._warmup_vals: list[float] = []
        self._history: list[float] = []
        self.warmed_up: bool = False
        self.mu0: float = 0.0
        self.sigma0: float = 0.1
        self.mu: float = 0.0
        self.sigma: float = 0.1

    @property
    def history(self) -> list[float]:
        return self._history

    def observe(self, entropy: float, think_step: int) -> EntropyObservation:
        h = float(max(0.0, entropy))
        self._history.append(h)

        if not self.warmed_up:
            self._warmup_vals.append(h)
            if len(self._warmup_vals) >= self.cfg.warmup_tokens or think_step + 1 >= self.cfg.warmup_tokens:
                arr = np.asarray(self._warmup_vals, dtype=np.float64)
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                sig = max(1.4826 * mad, 0.08)
                self.mu0 = med
                self.sigma0 = sig
                self.mu = med
                self.sigma = sig
                self.warmed_up = True
            return EntropyObservation(
                entropy=h,
                z_score=0.0,
                mu=self.mu,
                sigma=self.sigma,
                warmed_up=self.warmed_up,
            )

        z = (h - self.mu) / max(self.sigma, 0.08)
        # Update running baseline ONLY on non-spike steps so sharp uncertainty bursts remain salient.
        if z <= self.cfg.z_trig:
            a = self.cfg.ema_alpha
            self.mu = (1.0 - a) * self.mu + a * h
            dev = abs(h - self.mu)
            self.sigma = max(0.08, (1.0 - a) * self.sigma + a * (1.4826 * dev))
        return EntropyObservation(
            entropy=h,
            z_score=float(z),
            mu=self.mu,
            sigma=self.sigma,
            warmed_up=True,
        )

    def recent_mean_entropy(self) -> float:
        if not self._history:
            return 0.0
        win = self._history[-self.cfg.stop_window :]
        return float(sum(win) / len(win))

    def should_early_stop(
        self,
        *,
        think_step: int,
        at_paragraph_end: bool,
        hit_reflection_cue: bool,
        recent_has_new_visual_cue: bool,
        ref_count: int,
    ) -> tuple[bool, str]:
        """Decide whether to emit ``</think>`` early without arbitrary absolute thresholds."""
        if think_step < self.cfg.min_think_tokens or not self.warmed_up:
            return False, ""

        if hit_reflection_cue and ref_count >= self.cfg.max_reflections:
            return True, "budget_exhausted"

        if at_paragraph_end and not recent_has_new_visual_cue:
            recent_mean = self.recent_mean_entropy()
            stop_bound = max(
                self.cfg.gamma_stop * self.mu0,
                vcd_singleton_entropy_bound(self.cfg.apcd_beta),
            )
            if recent_mean <= stop_bound:
                return True, "relative_convergence"

        return False, ""

    def should_trigger_mid_cot(
        self,
        *,
        think_step: int,
        z_score: float,
        at_sentence_end: bool,
        hit_reflection_cue: bool,
        hit_visual_cue: bool,
        steps_since_trigger: int,
        ref_count: int,
        trigger_mode: str,
        periodic_interval: int | None = None,
        rng: random.Random | None = None,
        target_random_remaining: int | None = None,
        approx_sentences_left: int = 8,
    ) -> tuple[bool, str]:
        """Evaluate trigger gate across all H2 falsification modes."""
        if trigger_mode == "never" or ref_count >= self.cfg.max_reflections:
            return False, ""

        if trigger_mode == "periodic":
            interval = int(periodic_interval or self.cfg.periodic_interval)
            if think_step > 0 and think_step % interval == 0:
                return True, f"periodic@{interval}"
            return False, ""

        if not self.warmed_up or think_step < self.cfg.warmup_tokens:
            return False, ""
        if steps_since_trigger < self.cfg.min_trigger_gap:
            return False, ""

        if trigger_mode == "random":
            if not at_sentence_end:
                return False, ""
            if target_random_remaining is not None:
                if target_random_remaining <= 0:
                    return False, ""
                p = min(1.0, float(target_random_remaining) / max(1, approx_sentences_left))
            else:
                p = self.cfg.random_trigger_prob
            gen = rng if rng is not None else random
            if gen.random() < p:
                return True, "random_matched"
            return False, ""

        if trigger_mode == "entropy_only":
            if z_score > self.cfg.z_trig:
                return True, "entropy_spike"
            return False, ""

        if trigger_mode == "keyword_only":
            if hit_reflection_cue or (at_sentence_end and hit_visual_cue):
                return True, "keyword_cue"
            return False, ""

        if trigger_mode == "adaptive":
            if z_score > self.cfg.z_trig:
                return True, "entropy_spike"
            if hit_reflection_cue:
                return True, "reflection_cue"
            if at_sentence_end and hit_visual_cue:
                return True, "visual_cue"
            return False, ""

        raise ValueError(f"unknown trigger_mode: {trigger_mode!r}")


# --------------------------------------------------------------------------- Offline H1 Calibrator

def compute_roc_youden(
    pos_scores: list[float] | np.ndarray,
    neg_scores: list[float] | np.ndarray,
) -> dict[str, float]:
    """Compute empirical AUROC and Youden's J optimal threshold ``max(TPR - FPR)``."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return {"auroc": 0.5, "best_threshold": 0.0, "youden_j": 0.0, "tpr": 0.0, "fpr": 0.0}

    thresholds = np.unique(np.concatenate([pos, neg]))[::-1]
    best_j = -1.0
    best_thr = float(thresholds[0])
    best_tpr = 0.0
    best_fpr = 0.0
    tprs: list[float] = [0.0]
    fprs: list[float] = [0.0]

    for thr in thresholds:
        tpr = float(np.mean(pos >= thr))
        fpr = float(np.mean(neg >= thr))
        tprs.append(tpr)
        fprs.append(fpr)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_thr = float(thr)
            best_tpr = tpr
            best_fpr = fpr

    tprs.append(1.0)
    fprs.append(1.0)
    auroc = float(np.trapezoid(tprs, fprs) if hasattr(np, "trapezoid") else np.trapz(tprs, fprs))
    return {
        "auroc": round(auroc, 4),
        "best_threshold": round(best_thr, 4),
        "youden_j": round(best_j, 4),
        "tpr": round(best_tpr, 4),
        "fpr": round(best_fpr, 4),
    }


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("records*.jsonl"))
        if not files:
            files = sorted(path.glob("*.jsonl"))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            out[(str(rec.get("id", "")), str(rec.get("condition", "")))] = rec
    return list(out.values())


def calibrate_from_records(
    *,
    thinking_records_path: str | Path,
    instruct_records_path: str | Path | None = None,
    output_dir: str | Path,
    base_cfg: SavpConfig | None = None,
) -> dict[str, Any]:
    """Run H1 offline statistical calibration on held-out baseline records.

    Partitions samples into:
      - ``overthink_victim``: Instruct✓ & Thinking✗ (or wrong + long CoT when Instruct absent)
      - ``think_beneficiary``: Instruct✗ & Thinking✓ (or correct Thinking)
    Computes ROC / Youden's J optimal ``gamma_stop`` / ``z_trig`` and exports
    ``calibration_params.json`` + ``calibration_report.md``.
    """
    cfg = base_cfg or SavpConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    think_recs = _load_jsonl_records(Path(thinking_records_path))
    if not think_recs:
        raise ValueError(f"no Thinking records found at {thinking_records_path}")
    # Keep baseline/clean records if multiple conditions live in the same file.
    base_recs = [
        r for r in think_recs if str(r.get("condition", "baseline")) in ("baseline", "clean")
    ] or think_recs

    inst_by_id: dict[str, dict[str, Any]] = {}
    if instruct_records_path:
        for r in _load_jsonl_records(Path(instruct_records_path)):
            if str(r.get("condition", "baseline")) in ("baseline", "clean", "instruct"):
                inst_by_id[str(r.get("id", ""))] = r

    victims: list[dict[str, Any]] = []
    beneficiaries: list[dict[str, Any]] = []
    med_tokens = float(np.median([int(r.get("generated_tokens", 0)) for r in base_recs]))

    for rec in base_recs:
        sid = str(rec.get("id", ""))
        t_ok = float(rec.get("score", 0.0)) >= 0.5
        if sid in inst_by_id:
            i_ok = float(inst_by_id[sid].get("score", 0.0)) >= 0.5
            if i_ok and not t_ok:
                victims.append(rec)
            elif t_ok and not i_ok:
                beneficiaries.append(rec)
        else:
            toks = int(rec.get("generated_tokens", 0))
            if not t_ok and toks >= med_tokens:
                victims.append(rec)
            elif t_ok:
                beneficiaries.append(rec)

    def _feat_vector(recs: list[dict[str, Any]], key: str, default: float) -> list[float]:
        return [float(r.get(key, default)) for r in recs if r.get(key) is not None]

    victim_toks = [float(r.get("generated_tokens", 0)) for r in victims]
    benef_toks = [float(r.get("generated_tokens", 0)) for r in beneficiaries]
    victim_mu0 = _feat_vector(victims, "warmup_mu0", 0.0)
    benef_mu0 = _feat_vector(beneficiaries, "warmup_mu0", 0.0)
    victim_max_z = _feat_vector(victims, "max_entropy_z", 0.0)
    benef_max_z = _feat_vector(beneficiaries, "max_entropy_z", 0.0)

    roc_len = compute_roc_youden(victim_toks, benef_toks)
    roc_z = compute_roc_youden(victim_max_z, benef_max_z) if (victim_max_z and benef_max_z) else None

    calibrated_z_trig = (
        float(np.clip(roc_z["best_threshold"], 1.4, 3.0))
        if roc_z and roc_z["auroc"] >= 0.55
        else float(cfg.z_trig)
    )
    # Estimate gamma_stop from low-entropy ratio when recorded; keep conservative default otherwise.
    victim_ratios = _feat_vector(victims, "min_recent_mu_ratio", cfg.gamma_stop)
    benef_ratios = _feat_vector(beneficiaries, "min_recent_mu_ratio", cfg.gamma_stop)
    roc_gamma = (
        compute_roc_youden([-x for x in victim_ratios], [-x for x in benef_ratios])
        if len(victim_ratios) >= 5 and len(benef_ratios) >= 5
        else None
    )
    calibrated_gamma_stop = (
        float(np.clip(-roc_gamma["best_threshold"], 0.40, 0.85))
        if roc_gamma and roc_gamma["auroc"] >= 0.55
        else float(cfg.gamma_stop)
    )

    params = {
        "n_total_records": len(base_recs),
        "n_overthink_victims": len(victims),
        "n_think_beneficiaries": len(beneficiaries),
        "roc_generated_tokens": roc_len,
        "roc_max_entropy_z": roc_z,
        "roc_gamma_stop": roc_gamma,
        "recommended_overrides": {
            "z_trig": round(calibrated_z_trig, 4),
            "gamma_stop": round(calibrated_gamma_stop, 4),
            "sink_mad_k": round(float(cfg.sink_mad_k), 4),
        },
        "summary_quantiles": {
            "victim_tokens_p50": round(float(np.median(victim_toks)), 1) if victim_toks else None,
            "beneficiary_tokens_p50": round(float(np.median(benef_toks)), 1) if benef_toks else None,
            "victim_mu0_p50": round(float(np.median(victim_mu0)), 4) if victim_mu0 else None,
            "beneficiary_mu0_p50": round(float(np.median(benef_mu0)), 4) if benef_mu0 else None,
        },
    }

    (out_dir / "calibration_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# SAVP-CoT H1 Statistical Calibration Report",
        "",
        f"- Total baseline records: `{len(base_recs)}`",
        f"- Overthinking victims (`Instruct✓ Thinking✗` / long-wrong): `{len(victims)}`",
        f"- Reasoning beneficiaries (`Instruct✗ Thinking✓` / correct): `{len(beneficiaries)}`",
        f"- Length separability AUROC: `{roc_len['auroc']}` (Youden J=`{roc_len['youden_j']}`, thr=`{roc_len['best_threshold']}`)",
    ]
    if roc_z is not None:
        md.append(
            f"- Entropy Z-spike AUROC: `{roc_z['auroc']}` (Youden J=`{roc_z['youden_j']}`, thr=`{roc_z['best_threshold']}`)"
        )
    md.extend([
        "",
        "## Frozen Calibrated Overrides (`calibration_params.json`)",
        f"- `savp.z_trig = {params['recommended_overrides']['z_trig']}`",
        f"- `savp.gamma_stop = {params['recommended_overrides']['gamma_stop']}`",
        f"- `savp.sink_mad_k = {params['recommended_overrides']['sink_mad_k']}`",
    ])
    (out_dir / "calibration_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return params


def apply_calibration_overrides(cfg: SavpConfig) -> SavpConfig:
    """Apply frozen ``recommended_overrides`` from ``cfg.calibration_file`` if configured."""
    if not cfg.calibration_file:
        return cfg
    p = Path(cfg.calibration_file)
    if not p.is_file():
        raise FileNotFoundError(f"savp.calibration_file not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    rec = payload.get("recommended_overrides", payload)
    updates: dict[str, Any] = {}
    for key in ("z_trig", "gamma_stop", "sink_mad_k", "box_threshold"):
        if key in rec and rec[key] is not None:
            updates[key] = float(rec[key])
    return replace(cfg, **updates) if updates else cfg
