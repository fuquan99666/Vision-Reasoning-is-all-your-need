import json
from pathlib import Path

import pytest

from vreason.core.records import RecordValidationError, StageRecord, load_records
from vreason.plugins.visualswap.records import load_stage_records, select_samples


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def test_load_records_accepts_schema_and_keeps_extra_fields(tmp_path):
    path = write_jsonl(tmp_path / "exp1.jsonl", [
        {"id": "s1", "output": "Answer: A", "pred": "A", "score": 1},
        {"id": "s2", "output": "Answer: B", "pred": 2, "score": 0,
         "ratio": 0.5},
    ])
    records = load_records(path)
    assert isinstance(records["s1"], StageRecord)
    assert records["s1"].score == 1.0
    assert records["s2"].pred == 2.0
    assert records["s2"].extra == {"ratio": 0.5}


def test_load_stage_records_and_select_samples(tmp_path):
    model = "Qwen3-VL-8B-Instruct"
    base = tmp_path / "visualswap" / model
    write_jsonl(base / "MathVista_MINI_exp1.jsonl", [
        {"id": "s1", "output": "A", "pred": "A", "score": 1},
        {"id": "s2", "output": "B", "pred": "B", "score": 1},
        {"id": "s3", "output": "C", "pred": "C", "score": 0},
    ])
    write_jsonl(base / "MathVista_MINI_exp3.jsonl", [
        {"id": "s1", "output": "B", "pred": "B", "score": 0},
        {"id": "s2", "output": "B", "pred": "B", "score": 1},
        {"id": "s3", "output": "C", "pred": "C", "score": 0},
    ])

    recs = load_stage_records(model, root=tmp_path)
    assert load_records(base / "MathVista_MINI_exp2.jsonl") == {}
    fails, oks = select_samples(recs, n_fail=5, n_ok=5)
    assert fails == ["s1"]
    assert oks == ["s2"]


def test_load_records_rejects_bad_score_before_model_use(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [
        {"id": "s1", "output": "A", "pred": "A", "score": "high"},
    ])
    with pytest.raises(RecordValidationError, match=r"bad\.jsonl:1.*score"):
        load_records(path)


def test_load_records_rejects_missing_field(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [
        {"id": "s1", "pred": "A", "score": 1},
    ])
    with pytest.raises(RecordValidationError, match="missing required field.*output"):
        load_records(path)


def test_load_records_rejects_malformed_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(RecordValidationError, match=r"bad\.jsonl:1.*invalid JSON"):
        load_records(path)


def test_load_records_rejects_wrong_id_type(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [
        {"id": 1, "output": "A", "pred": "A", "score": 1},
    ])
    with pytest.raises(RecordValidationError, match="field 'id'"):
        load_records(path)


def test_load_records_rejects_non_finite_score(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", [
        {"id": "s1", "output": "A", "pred": "A", "score": float("nan")},
    ])
    with pytest.raises(RecordValidationError, match=r"bad\.jsonl:1.*finite"):
        load_records(path)


def test_load_records_truncated_tail_only_when_allowed(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_text(
        '{"id": "s1", "output": "A", "pred": "A", "score": 1}\n'
        '{"id": "s2", "output": "B", "pred": ',
        encoding="utf-8",
    )
    with pytest.raises(RecordValidationError, match="invalid JSON"):
        load_records(path)
    records = load_records(path, allow_truncated_tail=True)
    assert set(records) == {"s1"}
