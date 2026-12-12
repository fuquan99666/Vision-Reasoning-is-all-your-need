"""Regression tests for experimental controls, integrity and resumption."""

import csv
import dataclasses
import json
from pathlib import Path

import pytest
from PIL import Image

from vreason.config import load_experiment_config
from vreason.core.method import RunContext
from vreason.diagnostics.datasets import (
    DiagSample, load_diagnostic_dataset, materialize_samples, score_diag_sample,
)
from vreason.diagnostics.hrbench import build_splits
from vreason.diagnostics.integrity import audit_results, prepare_run, verify_shard
from vreason.savp.calibration import extract_visual_subqueries
from vreason.savp.config import SavpConfig, resolve_condition_profile
from vreason.savp.saliency import CandidateRegion, SaliencyExpert


def sample(sid="x"):
    return DiagSample(sid, "VStarBench", Image.new("RGB", (32, 32)), "Choose", "mcq", "B")


@pytest.mark.parametrize("text,cap,thinking,answer", [
    ("Reasoning says Answer: B", True, True, False),
    ("<think>Answer: B</think>", False, False, True),
    ("</think>Answer: B", True, False, True),
    ("<think>Answer: B</think>I don't know", False, False, False),
    ("Reasoning says Answer: B", False, True, False),
])
def test_no_partial_credit(text, cap, thinking, answer):
    sc = score_diag_sample(sample(), text, hit_max_tokens=cap, expect_think=True)
    assert sc.pred is None and sc.score == 0
    assert (sc.truncated, sc.incomplete_think, sc.incomplete_answer) == (cap, thinking, answer)


def test_final_answers():
    assert score_diag_sample(sample(), "Answer: B").score == 1
    assert score_diag_sample(sample(), "Answer: A</think>\n(B)").score == 1
    assert score_diag_sample(sample(), "Answer: A</think>\n\\boxed{B}").score == 1
    assert score_diag_sample(sample(), "Answer: B", hit_max_tokens=True).score == 0
    numeric = dataclasses.replace(sample(), kind="open", gold="42", answer_type="integer")
    assert score_diag_sample(numeric, "42</think>Answer: 42").score == 1
    assert score_diag_sample(numeric, "42</think>Still comparing 42 and 13").pred is None
    assert score_diag_sample(numeric, "42</think>").pred is None


def test_coverage_and_resume(tmp_path):
    cfg = load_experiment_config(overrides={"runtime": {"resume": True}})
    ctx = RunContext("savp_cot", cfg, Path("model"), tmp_path)
    path = tmp_path / "records.jsonl"
    conds = ["baseline", "savp_static"]
    done, manifest = prepare_run(ctx, path, [sample()], 1, conds)
    assert not done
    rows = [json.dumps(dict(id="x", condition=c, model="model", method="savp_cot", score=1))
            for c in conds]
    path.write_text(rows[0] + "\n")
    with pytest.raises(RuntimeError, match="Incomplete"):
        verify_shard(path, manifest, [{"id": "x", "condition": conds[1], "error": "failed"}])
    with pytest.raises(ValueError, match="Incomplete"):
        audit_results(tmp_path)
    status = json.loads((tmp_path / "report/integrity.json").read_text())
    assert status["missing"] == [["x", "savp_static"]]
    done, _ = prepare_run(ctx, path, [sample()], 1, conds)
    assert set(done) == {("x", "baseline")}
    path.write_text("\n".join(rows) + "\n")
    verify_shard(path, manifest, [])
    assert audit_results(tmp_path)[1]["complete"]
    original = (tmp_path / "run_meta.json").read_bytes()
    for bad in [rows[1], "{broken"]:
        path.write_text("\n".join(rows + [bad]))
        with pytest.raises(ValueError):
            audit_results(tmp_path)
        with pytest.raises(ValueError):
            prepare_run(ctx, path, [sample()], 1, conds)
    path.write_text("\n".join(rows))
    changed = dataclasses.replace(ctx, cfg=load_experiment_config(overrides={
        "runtime": {"resume": True}, "generation": {"max_new_tokens": 123},
    }))
    for new_ctx, s in [(ctx, dataclasses.replace(sample(), question="changed")), (changed, sample())]:
        with pytest.raises(ValueError, match="incompatible resume"):
            prepare_run(new_ctx, path, [s], 1, conds)
        assert (tmp_path / "run_meta.json").read_bytes() == original
    done, manifest = prepare_run(ctx, path, [sample(), sample("y")], 2, conds)
    assert len(done) == 2 and len(manifest["sample_hashes"]) == 2
    assert path.read_bytes().endswith(b"\n")
    with pytest.raises(ValueError):
        audit_results(tmp_path)


def test_hr_split_by_image(tmp_path):
    source = tmp_path / "hr.tsv"
    with source.open("w") as f:
        f.write("index\timage\tquestion\tanswer\tA\tB\tC\tD\n")
        for i in range(8):
            img = Image.new("RGB", (40, 40), (i // 2, 0, 0))
            for j, answer in enumerate("ABCD"):
                idx = i * 4 + j
                img.save(tmp_path / f"{idx}.png")
                opts = ["wrong"] * 4
                opts[j] = "yes"
                f.write(f"{idx}\t{idx}.png\tQuestion {i}\t{answer}\t" + "\t".join(opts) + "\n")
    dest = tmp_path / "splits"
    build_splits(source, dest, 4)
    seen = set()
    for split in ["dev", "eval"]:
        path = dest / f"{split}.tsv"
        with path.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert sorted(r["answer"] for r in rows) == list("ABCD")
        images = {r["image_sha256"] for r in rows}
        assert not seen.intersection(images)
        seen.update(images)
        cfg = load_experiment_config(overrides={"diag": {"benchmark": "hrbench", "data_path": str(path)}})
        samples = load_diagnostic_dataset(cfg, defer_images=True)
        assert isinstance(samples[0].image, Path)
        assert next(materialize_samples(samples)).image.size == (40, 40)


def test_extraction_and_static_profiles():
    def terms(q):
        return extract_visual_subqueries("", q, is_pre_cot=True)
    assert terms("What is the color of the dustpan?\n(A) purple\n(B) red\nAnswer with the option's letter") == ["dustpan"]
    assert terms("Hint: Please answer at the end.\nQuestion: What is the material of the glove?\nChoices:\n(A) rubber") == ["glove"]
    assert not terms("Hint: Write at the end.\nQuestion: Calculate the sum of 1+3.")
    assert terms("Is the bell above or below the clock?")[:2] == ["bell", "clock"]
    for name in ["savp_static", "random_crop"]:
        p = resolve_condition_profile(name, SavpConfig())
        assert p.use_static_pool and not p.use_dynamic_pool
        assert not (p.use_apcd or p.use_early_stop or p.use_context_reset)
        assert p.sink_mode == p.reanchor_mode == "none"


def test_saliency_cache_invalidation(tmp_path, monkeypatch):
    calls = []
    def fake(self, img, phrases, **kw):
        calls.append(phrases)
        return [CandidateRegion((0.1, 0.2, 0.5, 0.5), 0.9, phrases[0], "gdino")]
    monkeypatch.setattr(SaliencyExpert, "_detect_gdino", fake)
    cfg = SavpConfig(saliency_cache_dir=str(tmp_path), saliency_backend="gdino_only")
    image = sample().image
    expert = SaliencyExpert(cfg, device="cpu")
    cold = expert.detect(image, ["cat"])
    warm = SaliencyExpert(cfg, device="cpu").detect(image, ["cat"])
    assert not cold.cache_hit and warm.cache_hit and cold.candidates == warm.candidates
    assert not expert.detect(image, ["dog"]).cache_hit
    image.putpixel((0, 0), (1, 0, 0))
    assert not expert.detect(image, ["cat"]).cache_hit
    changed = SaliencyExpert(dataclasses.replace(cfg, box_threshold=.5), device="cpu")
    assert not changed.detect(image, ["cat"]).cache_hit
    assert not changed.detect(image, [], question_fallback="(A) cat").candidates
    assert len(calls) == 4


def test_static_crop_cache(tmp_path):
    from vreason.savp.static_pool import CropPlan

    image = sample().image
    plan = CropPlan(image.size, 1, "random", box=(0, 0, 16, 16), output_size=(32, 32), random_iou=0.)
    def hit():
        return plan.slot(image, tmp_path).crop_img.info["savp_cache_hit"]
    assert not hit() and hit()
    next((tmp_path / "crops").glob("*.png")).write_bytes(b"broken")
    assert not hit() and hit()
    image.putpixel((0, 0), (255, 0, 0))
    assert not hit()
