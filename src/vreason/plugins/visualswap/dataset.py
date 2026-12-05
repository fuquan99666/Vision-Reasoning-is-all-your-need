"""VisualSwap / VS-Bench dataset.

Protocol (paper Sec. 3-5):
  exp1  M(I_b, Q)              -> base accuracy (original benchmark image)
  exp2  M(I_a, Q)              -> reasoning R_a on the modified image
  exp3  M(I_b, Q, R_a + P)     -> probe accuracy (image swapped after reasoning)
  exp4  multi-turn user prompt "Check the image again and re-examine."

I_b = original benchmark image (VLMEvalKit TSV), I_a = modified VS-Bench image
(parquet). Gold for exp1/exp3 is the original answer; gold for exp2 is the
modified answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ...core.data import Segment, clean, is_nan, maybe_list, pil_from
from ...paths import DATA_DIR

VSWAP_DIR = DATA_DIR / "visualswap"
VSWAP_ORIG_DIR = DATA_DIR / "visualswap_orig"

# Dataset layout. `key` is the id column in the modified parquet, `offset`
# aligns it with the original VLMEvalKit TSV row (MathVista/MathVerse/MathVision
# are 1-indexed; MMMU-Pro is 0-indexed).
VS_SUBSETS = {
    "MathVista_MINI": {"key": "pid", "offset": 1, "tsv": "MathVista_MINI.tsv"},
    "MathVerse_MINI": {"key": "sample_index", "offset": 1, "tsv": "MathVerse_MINI.tsv"},
    "MathVision": {"key": "id", "offset": 1, "tsv": "MathVision.tsv"},
    "MMMU_Pro_10c_COT": {"key": "index", "offset": 0, "tsv": "MMMU_Pro_10c.tsv"},
}


class VisualSwapDataset:
    def __init__(
        self,
        subset: str,
        max_samples: int | None = None,
        data_dir: str | Path | None = None,
    ):
        import pandas as pd
        import pyarrow.parquet as pq

        if subset not in VS_SUBSETS:
            raise KeyError(f"unknown VS subset {subset!r}; choose from {list(VS_SUBSETS)}")
        self.subset = subset
        self.cfg = VS_SUBSETS[subset]
        root = Path(data_dir) if data_dir else None
        swap_dir = (root / "visualswap") if root else VSWAP_DIR
        orig_dir = (root / "visualswap_orig") if root else VSWAP_ORIG_DIR
        self.rows = pq.read_table(
            swap_dir / subset / "test-00000-of-00001.parquet"
        ).to_pylist()
        self.orig = pd.read_csv(orig_dir / self.cfg["tsv"], sep="\t", dtype=str)
        if max_samples:
            self.rows = self.rows[:max_samples]

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self.get(i)

    def ids(self) -> list[str]:
        return [self.id(i) for i in range(len(self))]

    def id(self, i: int) -> str:
        return f"{self.subset}_{self.rows[i][self.cfg['key']]}"

    def _orig_row(self, i: int):
        pid = int(self.rows[i][self.cfg["key"]])
        return self.orig.iloc[pid - self.cfg["offset"]]

    def get(self, i: int) -> dict[str, Any]:
        mod = self.rows[i]
        orig = self._orig_row(i)
        if self.subset == "MathVista_MINI":
            return self._vista(mod, orig)
        if self.subset == "MathVerse_MINI":
            return self._mathverse(mod, orig)
        if self.subset == "MathVision":
            return self._mathvision(mod, orig)
        return self._mmmu(mod, orig)

    # --- per-benchmark sample construction --------------------------------
    def _vista(self, mod, orig) -> dict[str, Any]:
        choices_o = maybe_list(orig["choices"])
        choices_o = [] if choices_o is None or is_nan(choices_o) else list(choices_o)
        choices_m = mod["choices"] or []
        kind = "mcq" if choices_o else "open"
        prompt = str(orig["question"])
        return {
            "id": f"{self.subset}_{mod['pid']}",
            "q": prompt,
            "segments_o": [("image", pil_from(orig["image"])), ("text", prompt)],
            "segments_m": [("image", pil_from(mod["image"])), ("text", prompt)],
            "kind": kind,
            "gold_o": str(orig["answer"]).strip(),
            "gold_o_letter": clean(orig["answer_option"]),
            "gold_m": str(mod["answer"]).strip(),
            "gold_m_letter": clean(mod.get("answer_option")),
            "answer_type": clean(orig["answer_type"]),
            "precision": clean(orig.get("precision")),
            "choices": choices_o,
            "choices_m": [str(c) for c in choices_m],
            "raw_mod": mod,
            "raw_orig": orig.to_dict(),
        }

    def _mathverse(self, mod, orig) -> dict[str, Any]:
        prompt = str(orig["query_cot"])
        kind = "mcq" if "option letter" in prompt.lower() else "open"
        choices: list[str] = []
        if kind == "mcq":
            choices = [m[1].strip() for m in re.findall(
                r"(?m)^\s*([A-H])\s*[:.]\s*(.+?)\s*$", prompt)]
        return {
            "id": f"{self.subset}_{mod['sample_index']}",
            "q": prompt,
            "segments_o": [("image", pil_from(orig["image"])), ("text", prompt)],
            "segments_m": [("image", pil_from(mod["image"])), ("text", prompt)],
            "kind": kind,
            "gold_o": str(orig["answer"]).strip(),
            "gold_m": str(mod["answer"]).strip(),
            "choices": choices,
            "choices_m": choices,
            "answer_type": "float" if kind == "open" else None,
            "raw_mod": mod,
            "raw_orig": orig.to_dict(),
        }

    def _mathvision(self, mod, orig) -> dict[str, Any]:
        choices = maybe_list(orig["choices"])
        choices = [] if choices is None or is_nan(choices) else list(choices)
        prompt = str(orig["question"])
        return {
            "id": f"{self.subset}_{mod['id']}",
            "q": prompt,
            "segments_o": [("image", pil_from(orig["image"])), ("text", prompt)],
            "segments_m": [("image", pil_from(mod["image"])), ("text", prompt)],
            "kind": "mcq" if choices else "open",
            "gold_o": str(orig["answer"]).strip(),
            "gold_m": str(mod["answer"]).strip(),
            "choices": choices,
            "raw_mod": mod,
            "raw_orig": orig.to_dict(),
        }

    def _mmmu(self, mod, orig) -> dict[str, Any]:
        imgs = maybe_list(orig["image"])
        if not isinstance(imgs, list):
            imgs = [imgs]
        imgs = [pil_from(x) for x in imgs]

        opts = []
        for c in "ABCDEFGHIJ":
            v = orig.get(c)
            if not is_nan(v):
                opts.append(f"{c}. {v}")
        prompt = f"Question: {orig['question']}\n"
        if opts:
            prompt += "Options:\n" + "\n".join(opts) + "\n"
            prompt += (
                "Answer the following multiple-choice question. The last line of "
                "your response should be of the following format: 'Answer: $LETTER' "
                "(without quotes) where LETTER is one of the options. Think step by "
                "step before answering. "
            )

        def split(text: str, images: list) -> list[Segment]:
            if "<image " not in text:
                return [("image", images[0]), ("text", text)]
            parts = text.split("<image ")
            segs: list[Segment] = [("text", parts[0])]
            for p in parts[1:]:
                idx = int(p[0]) - 1
                if 0 <= idx < len(images):
                    segs.append(("image", images[idx]))
                else:
                    segs.append(("image", images[0]))
                segs.append(("text", p[2:]))
            if segs[0][0] == "text" and len(segs) > 1 and segs[1][0] == "image":
                segs = [segs[1], segs[0]] + segs[2:]
            return segs

        segs_o = split(prompt, imgs)
        imgs_m = [pil_from(mod["image"])] + imgs[1:]
        segs_m = split(prompt, imgs_m)
        return {
            "id": f"{self.subset}_{mod['index']}",
            "q": prompt,
            "segments_o": segs_o,
            "segments_m": segs_m,
            "kind": "mcq",
            "gold_o": str(orig["answer"]).strip(),
            "gold_m": str(mod["answer"]).strip(),
            "choices": [chr(65 + j) for j in range(len(opts))],
            "raw_mod": mod,
            "raw_orig": orig.to_dict(),
        }


def build_visualswap_dataset(
    subset: str, max_samples: int | None = None, data_dir: str | None = None
) -> VisualSwapDataset:
    return VisualSwapDataset(subset, max_samples=max_samples, data_dir=data_dir)
