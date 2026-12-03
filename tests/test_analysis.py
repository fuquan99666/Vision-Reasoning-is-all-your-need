import json
from pathlib import Path

import pytest

from visualswap.analysis import get_analysis
from visualswap.config import SummaryConfig


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_visualswap_summary(tmp_path, capsys):
    model = tmp_path / "Qwen3-VL-8B-Instruct"
    ids = ["MathVista_MINI_1", "MathVista_MINI_2", "MathVista_MINI_3"]
    e1 = [{"id": i, "output": "", "pred": "A", "score": s}
          for i, s in zip(ids, [1, 1, 0])]
    e2 = [{"id": i, "output": "", "pred": "B", "score": s}
          for i, s in zip(ids, [1, 0, 0])]
    e3 = [{"id": i, "output": "", "pred": "B", "score": s}
          for i, s in zip(ids, [0, 0, 1])]
    e4 = [{"id": i, "output": "", "pred": "A", "score": 1}
          for i in ids]
    for name, rows in [("exp1", e1), ("exp2", e2), ("exp3", e3), ("exp4", e4)]:
        write_jsonl(model / f"MathVista_MINI_{name}.jsonl", rows)

    out = get_analysis("visualswap")(SummaryConfig(root=str(tmp_path), paper=False))
    r = out["Qwen3-VL-8B-Instruct"]["MathVista_MINI"]
    assert r["n"] == 3
    assert r["base"] == pytest.approx(200 / 3)
    assert r["probe"] == pytest.approx(100 / 3)
    assert r["inertia_fail"] == 2
    assert r["inertia_match"] == 2
    assert r["multiturn"] == 100.0
    assert "Local VisualSwap reproduction" in capsys.readouterr().out
