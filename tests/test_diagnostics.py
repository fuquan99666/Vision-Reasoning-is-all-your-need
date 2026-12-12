"""CPU unit & integration tests for the Qwen3-VL diagnostic experiments suite."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vreason.cli import main as cli_main
from vreason.config import ConfigError, SummaryConfig, load_experiment_config
from vreason.diagnostics.analysis import HUB_SAFE_LIMIT_BYTES, load_diag_records
from vreason.diagnostics.attention import DEPTH_BANDS, SpanTracker, summarize_attention_trace
from vreason.diagnostics.datasets import (
    DiagSample,
    _load_image,
    available_benchmarks,
    detect_image_issue_awareness,
    load_diagnostic_dataset,
    score_diag_sample,
)
from vreason.diagnostics.perturb import (
    compute_edge_saliency_map,
    make_gaussian_noise_image,
    mask_image_by_grid,
    parse_perturb_condition,
)
from vreason.plugins import get_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_test_image(w: int = 128, h: int = 96) -> Image.Image:
    """Create a synthetic RGB image with a high-contrast square in the top-left corner."""
    arr = np.full((h, w, 3), 235, dtype=np.uint8)
    arr[8:36, 8:40] = [20, 40, 210]
    arr[14:30, 14:34] = [245, 220, 30]
    return Image.fromarray(arr, mode="RGB")


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- 1. Config & CLI

def test_preset_configs_validate_and_cli_lists_diag(capsys):
    for name in (
        "exp_a_perturb_occlusion.json",
        "exp_b_repeat_image.json",
        "exp_c_periodic_inject.json",
    ):
        cfg = load_experiment_config(REPO_ROOT / "configs" / "diag" / name)
        assert cfg.diag.benchmark == "vstar"
        assert cfg.diag.shallow_layers == (2, 3, 4, 5)
        assert cfg.diag.mid_layers == (16, 17, 18, 19)
        assert cfg.diag.deep_layers == (30, 31, 32, 33)

    cfg_c = load_experiment_config(REPO_ROOT / "configs" / "diag" / "exp_c_periodic_inject.json")
    assert cfg_c.generation.max_new_tokens == 8192
    assert cfg_c.diag.inject_interval == 512
    assert cfg_c.diag.inject_on_think_end_if_none is True

    cli_main(["list"])
    out = capsys.readouterr().out
    for method_name in ("diag_perturb", "diag_repeat", "diag_inject", "diag"):
        assert method_name in out


def test_diag_config_rejects_invalid_options():
    with pytest.raises(ConfigError, match="unknown condition"):
        load_experiment_config(overrides={"diag": {"inject_conditions": ["bogus_mode"]}})
    with pytest.raises(ConfigError, match="inject_interval"):
        load_experiment_config(overrides={"diag": {"inject_interval": 0}})
    with pytest.raises(ConfigError, match="repeat_counts"):
        load_experiment_config(overrides={"diag": {"repeat_counts": [0, 2]}})


# --------------------------------------------------------------------------- 2. Datasets & Scoring

def test_dataset_adapters_tsv_jsonl_parquet(tmp_path):
    assert {"mathvista_orig", "vstar", "hrbench", "tsv", "jsonl"} <= set(available_benchmarks())
    img = _make_test_image()

    # 1) TSV adapter (VLMEvalKit style)
    tsv_path = tmp_path / "VStarBench.tsv"
    tsv_path.write_text(
        "index\timage\tquestion\tA\tB\tC\tD\tanswer\tcategory\n"
        f"10\t{_png_b64(img)}\tWhat color is the box?\tRed\tBlue\tGreen\tBlack\tB\tdirect_attributes\n",
        encoding="utf-8",
    )
    cfg_tsv = load_experiment_config(overrides={
        "diag": {"benchmark": "vstar", "data_path": str(tsv_path)},
    })
    samples = load_diagnostic_dataset(cfg_tsv)
    assert len(samples) == 1
    s = samples[0]
    assert s.id == "VStarBench_10"
    assert s.kind == "mcq"
    assert s.gold == "B"
    assert s.category == "direct_attributes"
    assert "Options:" in s.question
    assert s.image.size == (128, 96)

    # 2) JSONL adapter with relative image path
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img.save(img_dir / "q1.png")
    jsonl_path = tmp_path / "custom.jsonl"
    jsonl_path.write_text(
        json.dumps({
            "id": "c1",
            "image": "q1.png",
            "question": "Compute 12 + 30.",
            "answer": "42",
            "kind": "open",
            "answer_type": "integer",
        }) + "\n",
        encoding="utf-8",
    )
    cfg_jsonl = load_experiment_config(overrides={
        "diag": {"benchmark": "jsonl", "data_path": str(jsonl_path), "image_root": str(img_dir)},
    })
    s_jsonl = load_diagnostic_dataset(cfg_jsonl)
    assert len(s_jsonl) == 1
    assert s_jsonl[0].kind == "open"
    assert s_jsonl[0].gold == "42"

    # 3) Parquet adapter (HRBench style)
    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    pq_path = tmp_path / "hr.parquet"
    table = pa.Table.from_pylist([{
        "index": 7,
        "image": {"bytes": buf.getvalue()},
        "question": "Which side is the square?",
        "A": "Left",
        "B": "Right",
        "answer": "A",
        "category": "fsp",
    }])
    pq.write_table(table, pq_path)
    cfg_pq = load_experiment_config(overrides={
        "diag": {"benchmark": "hrbench", "data_path": str(pq_path)},
    })
    s_pq = load_diagnostic_dataset(cfg_pq)
    assert len(s_pq) == 1
    assert s_pq[0].gold == "A"
    assert s_pq[0].category == "fsp"


def test_load_image_accepts_base64_longer_than_path_max():
    arr = np.random.default_rng(0).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    encoded = _png_b64(Image.fromarray(arr))
    assert len(encoded) > 4096
    assert _load_image(encoded).size == (128, 128)


def test_scoring_prefers_post_think_and_detects_awareness():
    sample = DiagSample(
        id="t1", benchmark="vstar", image=_make_test_image(),
        question="Pick color", kind="mcq", gold="B", choices=["Red", "Blue"],
    )
    # Intermediate guess A inside <think>, final Answer: B after </think>
    text = "<think>Maybe it is A... wait no, looking closer it is Blue (B).</think>\nAnswer: B"
    sc = score_diag_sample(sample, text, think_end="</think>", hit_max_tokens=False)
    assert sc.score == 1.0
    assert sc.pred == "B"
    assert sc.has_think_end is True
    assert sc.truncated is False
    assert sc.issue_aware is False

    # Truncated without </think>
    sc_trunc = score_diag_sample(sample, "<think>Still reasoning...", hit_max_tokens=True)
    assert sc_trunc.truncated is True
    assert sc_trunc.has_think_end is False

    # Issue awareness detection (EN & ZH)
    aware_noimg, ev1 = detect_image_issue_awareness("<think>Wait, there is no image provided here.</think>")
    assert aware_noimg and any("missing_image_en" in e for e in ev1)

    aware_noise, ev2 = detect_image_issue_awareness("The picture appears to be pure noise / random noise.")
    assert aware_noise and any("noise_image_en" in e for e in ev2)

    aware_occ, ev3 = detect_image_issue_awareness("图中目标区域被遮挡，无法辨认具体数字。")
    assert aware_occ and any("occluded_image_zh" in e for e in ev3)

    # Normal reasoning mentioning 'background' should NOT trigger false positive
    aware_clean, _ = detect_image_issue_awareness("The mug is on the left side of the table. Answer: B")
    assert aware_clean is False


# --------------------------------------------------------------------------- 3. Perturbations & Saliency

def test_perturbations_and_saliency_masking():
    assert parse_perturb_condition("clean")["kind"] == "clean"
    assert parse_perturb_condition("no_image")["kind"] == "no_image"
    assert parse_perturb_condition("saliency_mask_30") == {"kind": "mask", "mode": "top_salient", "ratio": 0.3}
    assert parse_perturb_condition("low_saliency_mask_50") == {"kind": "mask", "mode": "bottom_salient", "ratio": 0.5}
    with pytest.raises(ValueError):
        parse_perturb_condition("unknown_mode")

    img = _make_test_image(128, 96)
    n_std = make_gaussian_noise_image(img, seed=1, mode="standard")
    n_mat = make_gaussian_noise_image(img, seed=1, mode="matched")
    assert n_std.size == img.size
    assert n_mat.size == img.size
    assert np.asarray(n_std).std() > 20.0

    sal = compute_edge_saliency_map(img, grid_h=8, grid_w=8)
    assert sal.shape == (8, 8)
    # Top-left quadrant holds the high-contrast square; bottom-right is flat background.
    assert sal[:4, :4].mean() > sal[4:, 4:].mean()

    occ_rand, m_rand = mask_image_by_grid(img, sal, ratio=0.25, mode="random", fill="mean", seed=7)
    occ_top, m_top = mask_image_by_grid(img, sal, ratio=0.25, mode="top_salient", fill="zero", seed=7)
    occ_bot, m_bot = mask_image_by_grid(img, sal, ratio=0.25, mode="bottom_salient", fill="gaussian", seed=7)

    assert occ_rand.size == img.size
    assert occ_top.size == img.size
    assert occ_bot.size == img.size
    # Exact same number of occluded grid cells across all three modes!
    assert m_rand.sum() == m_top.sum() == m_bot.sum() == 16
    # Top-salient masks higher-saliency cells than bottom-salient.
    assert sal[m_top].mean() > sal[m_bot].mean()


# --------------------------------------------------------------------------- 4. SpanTracker & Attention

class _FakeTokenizer:
    """Minimal ChatML tokenizer for testing SpanTracker without transformers."""

    _VOCAB = {
        "<|im_start|>": 100,
        "<|im_end|>": 101,
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
        "<|image_pad|>": 151655,
        "system": 200,
        "user": 201,
        "assistant": 202,
        "\n": 203,
        "<think>": 204,
    }
    _REV = {v: k for k, v in _VOCAB.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._VOCAB.get(tok, -1)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._REV.get(i, f"w{i}") for i in ids)


def test_span_tracker_partition_and_aggregation():
    tok = _FakeTokenizer()
    # [system: 20,21] [user: 3 repeated 2x2 images + question 30,31,32] [assistant <think>]
    img_block = [151652, 151655, 151655, 151655, 151655, 151653]
    prompt_ids = (
        [100, 200, 203, 20, 21, 101, 203]  # system turn
        + [100, 201, 203] + img_block + img_block + img_block + [30, 31, 32, 101, 203]  # user turn
        + [100, 202, 203, 204, 203]  # assistant prefix
    )
    st = SpanTracker.from_prompt_ids(prompt_ids, tokenizer=tok)
    st.verify_partition()
    assert len(st.regions["system"]) == 2
    assert len(st.regions["question"]) == 3
    assert len(st.image_orig_runs) == 3
    assert all(len(r) == 4 for r in st.image_orig_runs)

    # Simulate CoT generation + periodic vision/text injection + answer generation
    st.append_generated(5, in_think=True)
    st.append_injected(8, image_rel_indices=[1, 2, 3, 4])
    st.append_generated(3, in_think=False)
    st.verify_partition()

    rng = np.random.default_rng(123)
    raw = rng.random(st.total_len)
    attn = raw / raw.sum()
    agg = st.aggregate_attention(attn)

    assert agg["mass_sum"] == pytest.approx(1.0, abs=1e-6)
    assert agg["image_orig"] == pytest.approx(sum(agg["image_orig_per_copy"]), abs=1e-6)
    assert agg["total_image"] == pytest.approx(agg["image_orig"] + agg["injected_image"], abs=1e-6)
    assert agg["cot"] == pytest.approx(agg["cot_think"] + agg["cot_answer"], abs=1e-6)
    assert len(agg["injected_image_per_run"]) == 1

    smap = st.extract_spatial_map(attn, (2, 2), copy_idx=0)
    assert smap is not None and smap.shape == (2, 2)
    assert smap.sum() == pytest.approx(agg["image_orig_per_copy"][0], abs=1e-6)


# --------------------------------------------------------------------------- 5. Analysis, Plots & Hub Bundle

def _fake_trace_entry(step: int, kv_len: int, img_mass: float, inj_img: float = 0.0, per_copy=None) -> dict:
    rem = max(0.0, 1.0 - img_mass - inj_img)
    band = {
        "system": rem * 0.1,
        "image_orig": img_mass,
        "question": rem * 0.2,
        "template": rem * 0.15,
        "cot_think": rem * 0.45,
        "cot_answer": rem * 0.05,
        "cot": rem * 0.50,
        "injected_image": inj_img,
        "injected_other": rem * 0.05,
        "total_image": img_mass + inj_img,
        "mass_sum": 1.0,
    }
    if per_copy is not None:
        band["image_orig_per_copy"] = per_copy
    return {"step": step, "kv_len": kv_len, "phase": "think", "shallow": band, "mid": band, "deep": band}


def test_analysis_plots_and_hub_bundle_end_to_end(tmp_path):
    img = _make_test_image()
    (tmp_path / "samples").mkdir()
    img.save(tmp_path / "samples" / "s1__orig.png")
    (tmp_path / "spatial_maps").mkdir()

    # Save a compressed spatial map with saliency + mask grids
    np.savez_compressed(
        tmp_path / "spatial_maps" / "s1__periodic_vision.npz",
        maps=np.random.rand(4, 3, 6, 8).astype(np.float16),
        steps=np.array([0, 23, 24, 48], dtype=np.int32),
        phases=np.array(["think", "pre_lookback", "post_lookback", "answer"]),
        image_size=np.array([128, 96], dtype=np.int32),
        saliency_grid=np.random.rand(6, 8).astype(np.float32),
        mask_grid=np.zeros((6, 8), dtype=bool),
    )

    t_base = [_fake_trace_entry(s, 100 + s, 0.20 - 0.002 * s, per_copy=[0.12, 0.08]) for s in (0, 16, 32, 48)]
    t_inj = [_fake_trace_entry(s, 100 + s, 0.15, inj_img=0.12 if s >= 32 else 0.0) for s in (0, 16, 32, 48)]

    shard0 = [
        {
            "id": "s1", "benchmark": "VStarBench", "category": "direct_attributes",
            "kind": "mcq", "gold": "B", "condition": "baseline", "method": "diag_inject",
            "model": "Qwen3-VL-8B-Thinking", "question": "What color?",
            "output": "<think>Hmm</think>\nAnswer: A", "annotated_output": "<think>Hmm</think>\nAnswer: A",
            "score": 0.0, "pred": "A", "truncated": False, "issue_aware": False, "issue_evidence": [],
            "input_tokens": 100, "generated_tokens": 50, "n_injections": 0, "injection_events": [],
            "attention_trace": t_base, "attention_summary": summarize_attention_trace(t_base),
            "spatial_file": None, "preview_file": "s1__orig.png", "elapsed_s": 2.1,
        },
        {
            "id": "s1", "benchmark": "VStarBench", "category": "direct_attributes",
            "kind": "mcq", "gold": "B", "condition": "periodic_vision", "method": "diag_inject",
            "model": "Qwen3-VL-8B-Thinking", "question": "What color?",
            "output": "<think>Checked!</think>\nAnswer: B",
            "annotated_output": "<think>Start\n[INJECT #1 periodic_vision]\nChecked!</think>\nAnswer: B",
            "score": 1.0, "pred": "B", "truncated": False, "issue_aware": False, "issue_evidence": [],
            "input_tokens": 100, "generated_tokens": 52, "n_injections": 1,
            "injection_events": [{"injection_idx": 0, "step": 24, "kv_start": 124, "kv_end": 174, "chunk_len": 50, "image_tokens": 48, "mode": "periodic_vision", "trigger": "think_end_fallback"}],
            "attention_trace": t_inj, "attention_summary": summarize_attention_trace(t_inj),
            "spatial_file": "spatial_maps/s1__periodic_vision.npz", "preview_file": "s1__orig.png", "elapsed_s": 2.5,
        },
    ]
    shard1 = [
        {
            "id": "s2", "benchmark": "VStarBench", "category": "relative_position",
            "kind": "mcq", "gold": "A", "condition": "baseline", "method": "diag_inject",
            "model": "Qwen3-VL-8B-Thinking", "question": "Left or right?",
            "output": "<think>Left</think>\nAnswer: A", "annotated_output": "<think>Left</think>\nAnswer: A",
            "score": 1.0, "pred": "A", "truncated": False, "issue_aware": False, "issue_evidence": [],
            "input_tokens": 100, "generated_tokens": 40, "n_injections": 0, "injection_events": [],
            "attention_trace": t_base, "attention_summary": summarize_attention_trace(t_base),
            "spatial_file": None, "preview_file": None, "elapsed_s": 1.8,
        },
        {
            "id": "s2", "benchmark": "VStarBench", "category": "relative_position",
            "kind": "mcq", "gold": "A", "condition": "periodic_vision", "method": "diag_inject",
            "model": "Qwen3-VL-8B-Thinking", "question": "Left or right?",
            "output": "<think>Left</think>\nAnswer: A", "annotated_output": "<think>Left</think>\nAnswer: A",
            "score": 1.0, "pred": "A", "truncated": False, "issue_aware": False, "issue_evidence": [],
            "input_tokens": 100, "generated_tokens": 42, "n_injections": 1,
            "injection_events": [{"injection_idx": 0, "step": 24, "kv_start": 124, "kv_end": 174, "chunk_len": 50, "image_tokens": 48, "mode": "periodic_vision", "trigger": "interval"}],
            "attention_trace": t_inj, "attention_summary": summarize_attention_trace(t_inj),
            "spatial_file": None, "preview_file": None, "elapsed_s": 2.0,
        },
    ]

    (tmp_path / "records_shard0of2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in shard0) + "\n", encoding="utf-8"
    )
    (tmp_path / "records_shard1of2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in shard1) + "\n", encoding="utf-8"
    )

    loaded = load_diag_records(tmp_path)
    assert len(loaded) == 4

    summary = get_analysis("diag")(SummaryConfig(root=str(tmp_path), plots=True))
    assert summary["baseline_condition"] == "baseline"
    assert summary["results"]["baseline"]["accuracy"] == 50.0
    assert summary["results"]["periodic_vision"]["accuracy"] == 100.0
    assert summary["results"]["periodic_vision"]["rescued"] == 1
    assert summary["results"]["periodic_vision"]["hurt"] == 0
    assert summary["results"]["periodic_vision"]["interval_injections"] == 1
    assert summary["results"]["periodic_vision"]["think_end_fallback_injections"] == 1
    assert summary["results"]["periodic_vision"]["think_end_fallback_rate"] == 50.0

    report_dir = tmp_path / "report"
    assert (report_dir / "summary.json").is_file()
    md = (report_dir / "summary_table.md").read_text(encoding="utf-8")
    assert "Attention partition normalization check: **PASS**" in md
    assert "Lookbacks (int / pre-think)" in md
    cases = (report_dir / "cases_review.md").read_text(encoding="utf-8")
    assert "Rescued vs `baseline`" in cases

    fig_dir = report_dir / "figures"
    for expected in (
        "accuracy_and_length.png",
        "image_attention_by_condition.png",
        "attention_region_evolution.png",
        "attention_region_stacked_bar.png",
        "repeat_copy_attention.png",
        "lookback_aligned_attention.png",
    ):
        p = fig_dir / expected
        assert p.is_file() and p.stat().st_size > 1000
    assert (fig_dir / "spatial_overlays" / "s1__periodic_vision.png").is_file()

    hub_dir = report_dir / "hub_upload"
    assert (hub_dir / "MANIFEST.txt").is_file()
    assert summary["hub_upload"]["total_bytes"] <= HUB_SAFE_LIMIT_BYTES


# --------------------------------------------------------------------------- 6. Mock-Torch Engine & MRoPE

def test_engine_all_injection_modes_with_mock_torch():
    torch = pytest.importorskip("torch")
    from torch import nn

    from vreason.core.models.spec import ModelSpec
    from vreason.diagnostics.engine import (
        Qwen3VLDiagnosticEngine,
        make_vision_block_positions,
    )

    # Verify exact 3D MRoPE vision block positions: start(10) -> 2x3 grid(11..13) -> end(14) -> next(15)
    pos, next_pos = make_vision_block_positions(10, (1, 4, 6), spatial_merge_size=2)
    assert pos.shape == (3, 1, 8)  # 1 + (2*3) + 1
    assert int(pos[0, 0, 0]) == 10
    assert int(pos[0, 0, -1]) == 14
    assert next_pos == 15

    # Build a tiny 6-layer mock Qwen3-VL model that emits deterministic tokens and real softmax attention.
    class _MockAttn(nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.config = SimpleNamespace(_attn_implementation="sdpa")

        def forward(self, hidden_states, total_kv_len: int):
            bsz, q_len, _ = hidden_states.shape
            if self.config._attn_implementation == "eager":
                w = torch.full((bsz, 4, q_len, total_kv_len), 1.0 / total_kv_len)
                return hidden_states, w
            return hidden_states, None

    class _MockLang(nn.Module):
        def __init__(self, n_layers: int = 6, hidden: int = 16):
            super().__init__()
            self.embed_tokens = nn.Embedding(256, hidden)
            self.attns = nn.ModuleList([_MockAttn(i) for i in range(n_layers)])
            self.deepstack_calls = 0

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            position_ids=None,
            attention_mask=None,
            past_key_values=None,
            cache_position=None,
            use_cache=True,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
        ):
            hs = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            past_len = 0 if past_key_values is None else int(past_key_values["len"])
            total_kv = past_len + int(hs.shape[1])
            if visual_pos_masks is not None and deepstack_visual_embeds:
                assert int(visual_pos_masks.sum().item()) == int(deepstack_visual_embeds[0].shape[0])
                self.deepstack_calls += 1
            for attn in self.attns:
                hs, _ = attn(hs, total_kv_len=total_kv)
            return SimpleNamespace(last_hidden_state=hs, past_key_values={"len": total_kv})

    class _MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                vision_start_token_id=250,
                vision_end_token_id=251,
                image_token_id=252,
                vision_config=SimpleNamespace(spatial_merge_size=2),
            )
            self.language_model = _MockLang(n_layers=6, hidden=16)
            self.lm_head = nn.Linear(16, 256, bias=False)
            self.rope_deltas = torch.tensor([[0]], dtype=torch.long)
            self._step = 0

        @property
        def model(self):
            return self

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

        def get_image_features(self, pixel_values, image_grid_thw):
            n_img = int(image_grid_thw.prod().item() // 4)
            img = torch.randn(n_img, 16)
            ds = [torch.randn(n_img, 16) for _ in range(3)]
            return (img,), ds

        def forward(self, input_ids, pixel_values=None, image_grid_thw=None, use_cache=True, **kwargs):
            out = self.language_model(input_ids=input_ids, use_cache=use_cache)
            logits = self.lm_head(out.last_hidden_state)
            return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

    class _MockProc:
        class _Tok:
            eos_token_id = 255
            vocab_size = 240
            all_special_ids = [250, 251, 252, 255]

            def convert_tokens_to_ids(self, tok: str):
                return {"<|vision_start|>": 250, "<|vision_end|>": 251, "<|image_pad|>": 252}.get(tok, -1)

            def __call__(self, text: str, add_special_tokens: bool = False):
                return SimpleNamespace(input_ids=[10, 11, 12])

            def decode(self, ids: list[int], skip_special_tokens: bool = False):
                return " ".join(str(i) for i in ids)

        def __init__(self):
            self.tokenizer = self._Tok()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "mock_prompt"

        def __call__(self, text, images=None, return_tensors="pt"):
            n_imgs = len(images) if images else 0
            ids = [1, 2]
            for _ in range(n_imgs):
                ids += [250, 252, 252, 252, 252, 251]
            ids += [3, 4]
            out = {"input_ids": torch.tensor([ids], dtype=torch.long)}
            if n_imgs:
                out["pixel_values"] = torch.zeros((n_imgs * 16, 3))
                out["image_grid_thw"] = torch.tensor([[1, 4, 4]] * n_imgs, dtype=torch.long)
            return out

    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 12, "temperature": 0.0},
        "diag": {
            "inject_interval": 4,
            "max_injections": 2,
            "shallow_layers": [0, 1],
            "mid_layers": [2, 3],
            "deep_layers": [4, 5],
            "saliency_layers": [2, 3, 4, 5],
            "attn_every": 4,
        },
    })
    model = _MockModel()
    proc = _MockProc()
    spec = ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252)
    engine = Qwen3VLDiagnosticEngine(model, proc, spec, device="cpu")
    img = _make_test_image()

    # Saliency extraction
    smap, hw = engine.compute_self_attn_saliency(img, "What?", cfg)
    assert hw == (2, 2) and smap.shape == (2, 2)

    # All 6 injection modes + no_image
    for mode in (
        "baseline",
        "periodic_text",
        "periodic_vision",
        "periodic_vision_text",
        "periodic_random_gaussian",
        "periodic_random_tokens",
    ):
        res = engine.generate(question="What?", images=[img], cfg=cfg, inject_mode=mode, max_new_tokens=10)
        assert res.generated_tokens == 10
        if mode != "baseline":
            assert len(res.injection_events) == 2
        assert len(res.attention_trace) >= 3
        for rec in res.attention_trace:
            for band in DEPTH_BANDS:
                assert rec[band]["mass_sum"] == pytest.approx(1.0, abs=1e-5)

    assert model.language_model.deepstack_calls >= 4  # periodic_vision + periodic_vision_text (2x each)

    # No-image run
    res_blind = engine.generate(question="What?", images=None, cfg=cfg, inject_mode="baseline", max_new_tokens=6)
    assert res_blind.n_image_runs == 0
    assert res_blind.generated_tokens == 6
