"""Unit and integration tests for SAVP-CoT (Stage 0-4 + H1-H5).

Written with standard ``unittest.TestCase`` so it runs cleanly under both
``python -m unittest`` (CPU-only environments without pytest/torch) and ``pytest``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vreason.cli import main as cli_main
from vreason.config import ConfigError, SummaryConfig, load_experiment_config
from vreason.diagnostics.attention import SpanTracker
from vreason.plugins import get_analysis
from vreason.savp.cache_ops import (
    compact_cache_and_spans,
    detect_visual_sinks_mad,
    verify_cache_span_invariant,
)
from vreason.savp.calibration import (
    OnlineEntropyTracker,
    apply_calibration_overrides,
    calibrate_from_records,
    compute_roc_youden,
    extract_visual_subqueries,
    is_paragraph_boundary,
    is_sentence_boundary,
    vcd_singleton_entropy_bound,
)
from vreason.savp.config import (
    VALID_SAVP_CONDITIONS,
    SavpConfig,
    resolve_condition_profile,
)
from vreason.savp.pool import StructuredVisualPool, compute_iou, pad_and_crop_highres
from vreason.savp.saliency import (
    CandidateRegion,
    SaliencyExpert,
    run_saliency_sanity_check,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_test_image(w: int = 200, h: int = 160) -> Image.Image:
    arr = np.full((h, w, 3), 215, dtype=np.uint8)
    arr[20:70, 30:90] = [25, 90, 210]
    arr[90:140, 110:170] = [210, 50, 40]
    return Image.fromarray(arr, mode="RGB")


class TestSavpConfigAndCli(unittest.TestCase):
    def test_all_preset_configs_and_cli_list(self) -> None:
        preset_files = [
            "stage0_saliency_check.json",
            "stage0_calib_split.json",
            "stage1_decode_ctrl.json",
            "stage2_static_pool.json",
            "stage3_dynamic_pool.json",
            "stage4_full_ablation.json",
            "exp_h2_trigger_gate.json",
            "exp_h3_write_gate.json",
        ]
        for fname in preset_files:
            cfg = load_experiment_config(REPO_ROOT / "configs" / "savp" / fname)
            self.assertEqual(cfg.diag.spatial_max_snapshots, 12)
            self.assertTrue(hasattr(cfg, "savp"))
            if "stage0" not in fname:
                self.assertEqual(cfg.generation.max_new_tokens, 8192)
                self.assertEqual(cfg.diag.benchmark, "vstar")

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["list"])
        out = buf.getvalue()
        self.assertIn("savp_cot", out)
        self.assertIn("savp_calib", out)
        self.assertIn("savp", out)

    def test_config_validation_and_condition_profiles(self) -> None:
        with self.assertRaises(ConfigError):
            load_experiment_config(overrides={"savp": {"conditions": ["not_a_cond"]}})
        with self.assertRaises(ConfigError):
            load_experiment_config(overrides={"savp": {"z_trig": 0.0}})
        with self.assertRaises(ConfigError):
            load_experiment_config(overrides={"savp": {"min_area_ratio": 0.8, "max_area_ratio": 0.5}})
        with self.assertRaises(ConfigError):
            load_experiment_config(overrides={"savp": {"apcd_beta": 1.0}})

        cfg = SavpConfig()
        for cond in VALID_SAVP_CONDITIONS:
            prof = resolve_condition_profile(cond, cfg)
            self.assertEqual(prof.name, cond)

        p1 = resolve_condition_profile("stage1_ctrl", cfg)
        self.assertTrue(p1.use_early_stop)
        self.assertTrue(p1.use_apcd)
        self.assertFalse(p1.use_static_pool)

        p4 = resolve_condition_profile("stage4_full", cfg)
        self.assertTrue(p4.use_dynamic_pool)
        self.assertTrue(p4.use_context_reset)
        self.assertEqual(p4.sink_mode, "mask")
        self.assertEqual(p4.reanchor_mode, "inplace_mrope")

        ph3 = resolve_condition_profile("pool_gdino_top1_nogate", cfg)
        self.assertTrue(ph3.threshold_free_top1)
        self.assertEqual(ph3.saliency_backend, "gdino_only")


class TestCalibrationAndPhrases(unittest.TestCase):
    def test_sentence_and_paragraph_boundaries(self) -> None:
        self.assertTrue(is_paragraph_boundary("hello world\n\n"))
        self.assertTrue(is_sentence_boundary("The sign says stop. "))
        self.assertTrue(is_sentence_boundary("Line break\n"))
        self.assertFalse(is_sentence_boundary("Value is 3. "))
        self.assertFalse(is_sentence_boundary("mid token"))

    def test_extract_visual_subqueries_skips_pure_math(self) -> None:
        math_think = "Wait, therefore x = 3 + 5 = 8 and the sum equals 12. $x^2 + y^2 = 16$."
        self.assertEqual(extract_visual_subqueries(math_think, is_pre_cot=False), [])

        vis_think = "Wait, let me check the red stop sign next to the wooden bench."
        phrases = extract_visual_subqueries(vis_think, is_pre_cot=False)
        self.assertTrue(any("stop sign" in p or "wooden bench" in p for p in phrases), phrases)

        q_phrases = extract_visual_subqueries("", "What color is the mug on the left of the laptop?", is_pre_cot=True)
        self.assertTrue(len(q_phrases) >= 1)

    def test_online_entropy_tracker_and_h2_triggers(self) -> None:
        cfg = SavpConfig(
            warmup_tokens=8,
            stop_window=4,
            min_think_tokens=10,
            min_trigger_gap=4,
            max_reflections=2,
            z_trig=2.0,
            gamma_stop=0.60,
            apcd_beta=0.1,
        )
        tracker = OnlineEntropyTracker(cfg)
        # Feed 8 warmup steps around 1.0 nat with slight variance
        for s, val in enumerate([0.95, 1.05, 1.00, 0.92, 1.08, 1.01, 0.98, 1.02]):
            obs = tracker.observe(val, s)
        self.assertTrue(obs.warmed_up)
        self.assertAlmostEqual(tracker.mu0, 1.005, places=2)

        # Spike step should trigger Z-score > 2.0 and must NOT inflate EMA baseline mu
        mu_before = tracker.mu
        spike_obs = tracker.observe(2.5, 8)
        self.assertGreater(spike_obs.z_score, cfg.z_trig)
        self.assertEqual(tracker.mu, mu_before)

        trig, why = tracker.should_trigger_mid_cot(
            think_step=8,
            z_score=spike_obs.z_score,
            at_sentence_end=False,
            hit_reflection_cue=False,
            hit_visual_cue=False,
            steps_since_trigger=4,
            ref_count=0,
            trigger_mode="entropy_only",
        )
        self.assertTrue(trig)
        self.assertEqual(why, "entropy_spike")

        # Never mode never fires; periodic fires at interval; budget exhaustion stops
        self.assertFalse(
            tracker.should_trigger_mid_cot(
                think_step=8, z_score=5.0, at_sentence_end=True,
                hit_reflection_cue=True, hit_visual_cue=True,
                steps_since_trigger=10, ref_count=0, trigger_mode="never",
            )[0]
        )
        self.assertTrue(
            tracker.should_trigger_mid_cot(
                think_step=16, z_score=0.0, at_sentence_end=False,
                hit_reflection_cue=False, hit_visual_cue=False,
                steps_since_trigger=10, ref_count=0, trigger_mode="periodic", periodic_interval=16,
            )[0]
        )

        # Feed 4 low-entropy steps -> early stop should fire via relative convergence
        for s in range(9, 13):
            tracker.observe(0.20, s)
        stop_now, stop_why = tracker.should_early_stop(
            think_step=13,
            at_paragraph_end=True,
            hit_reflection_cue=False,
            recent_has_new_visual_cue=False,
            ref_count=0,
        )
        self.assertTrue(stop_now)
        self.assertEqual(stop_why, "relative_convergence")
        self.assertAlmostEqual(vcd_singleton_entropy_bound(0.1), 0.3046, places=3)

        # Budget exhaustion early stop
        stop_b, why_b = tracker.should_early_stop(
            think_step=13,
            at_paragraph_end=False,
            hit_reflection_cue=True,
            recent_has_new_visual_cue=True,
            ref_count=2,
        )
        self.assertTrue(stop_b)
        self.assertEqual(why_b, "budget_exhausted")

    def test_h1_roc_youden_and_calibration_roundtrip(self) -> None:
        roc = compute_roc_youden([10.0, 12.0, 14.0], [1.0, 2.0, 3.0])
        self.assertEqual(roc["auroc"], 1.0)
        self.assertEqual(roc["youden_j"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            think_file = tmp_p / "think.jsonl"
            inst_file = tmp_p / "inst.jsonl"
            think_rows = [
                {"id": f"q{i}", "condition": "baseline", "score": 0.0, "generated_tokens": 900 + i * 20, "max_entropy_z": 2.6 + 0.1 * i}
                for i in range(6)
            ] + [
                {"id": f"b{i}", "condition": "baseline", "score": 1.0, "generated_tokens": 200 + i * 10, "max_entropy_z": 1.1 + 0.05 * i}
                for i in range(6)
            ]
            inst_rows = [
                {"id": f"q{i}", "condition": "baseline", "score": 1.0} for i in range(6)
            ] + [
                {"id": f"b{i}", "condition": "baseline", "score": 0.0} for i in range(6)
            ]
            think_file.write_text("\n".join(json.dumps(r) for r in think_rows) + "\n", encoding="utf-8")
            inst_file.write_text("\n".join(json.dumps(r) for r in inst_rows) + "\n", encoding="utf-8")

            out_dir = tmp_p / "calib_out"
            params = calibrate_from_records(
                thinking_records_path=think_file,
                instruct_records_path=inst_file,
                output_dir=out_dir,
            )
            self.assertEqual(params["n_overthink_victims"], 6)
            self.assertEqual(params["n_think_beneficiaries"], 6)
            self.assertEqual(params["roc_max_entropy_z"]["auroc"], 1.0)
            self.assertTrue((out_dir / "calibration_params.json").is_file())
            self.assertTrue((out_dir / "calibration_report.md").is_file())

            cfg = SavpConfig(calibration_file=str(out_dir / "calibration_params.json"))
            loaded = apply_calibration_overrides(cfg)
            self.assertEqual(loaded.z_trig, params["recommended_overrides"]["z_trig"])


class TestPoolSaliencyCacheAndAnalysis(unittest.TestCase):
    def test_write_gate_iou_area_capacity_and_crop(self) -> None:
        img = _make_test_image(400, 300)
        cfg = SavpConfig(max_slots=2, box_threshold=0.30, iou_dedup_threshold=0.60, crop_min_side=224)
        pool = StructuredVisualPool(img, max_slots=cfg.max_slots)

        # Reject huge whole-image box
        ok, why, _ = pool.try_admit(
            CandidateRegion(bbox=(0.0, 0.0, 0.95, 0.95), score=0.9, query="whole", source="gdino"),
            step=0, cfg=cfg,
        )
        self.assertFalse(ok)
        self.assertEqual(why, "area_out_of_bounds")

        # Reject low-confidence box
        ok, why, _ = pool.try_admit(
            CandidateRegion(bbox=(0.1, 0.1, 0.3, 0.3), score=0.15, query="weak", source="gdino"),
            step=0, cfg=cfg,
        )
        self.assertFalse(ok)
        self.assertEqual(why, "low_confidence")

        # Threshold-free override admits the same box
        ok_free, _, _ = pool.try_admit(
            CandidateRegion(bbox=(0.1, 0.1, 0.3, 0.3), score=0.15, query="weak", source="gdino"),
            step=0, cfg=cfg, threshold_free_override=True,
        )
        self.assertTrue(ok_free)
        pool.slots.clear()

        # Admit slot 1, verify crop upscaling and IoU upgrade
        ok1, _, s1 = pool.try_admit(
            CandidateRegion(bbox=(0.1, 0.1, 0.3, 0.3), score=0.45, query="sign", source="gdino"),
            step=0, cfg=cfg,
        )
        self.assertTrue(ok1)
        self.assertGreaterEqual(min(s1.crop_img.size), 224)

        # High IoU + higher score upgrades unmounted slot
        ok_up, why_up, s_up = pool.try_admit(
            CandidateRegion(bbox=(0.11, 0.11, 0.31, 0.31), score=0.75, query="stop sign", source="gdino"),
            step=0, cfg=cfg,
        )
        self.assertTrue(ok_up)
        self.assertEqual(why_up, "upgraded_unmounted")
        self.assertEqual(len(pool.slots), 1)
        self.assertAlmostEqual(s_up.score, 0.75)

        # Mark slot 1 mounted; admit slot 2; slot 3 should be rejected when all mounted
        pool.slots[0].mounted = True
        ok2, _, s2 = pool.try_admit(
            CandidateRegion(bbox=(0.55, 0.55, 0.85, 0.85), score=0.60, query="bench", source="gdino"),
            step=10, cfg=cfg,
        )
        self.assertTrue(ok2)
        s2.mounted = True
        ok3, why3, _ = pool.try_admit(
            CandidateRegion(bbox=(0.55, 0.05, 0.85, 0.35), score=0.90, query="lamp", source="gdino"),
            step=20, cfg=cfg,
        )
        self.assertFalse(ok3)
        self.assertEqual(why3, "pool_full")
        self.assertGreater(compute_iou((0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)), 0.99)

        crop, pbox = pad_and_crop_highres(img, (0.2, 0.2, 0.4, 0.4), padding_ratio=0.10, min_side=16)
        self.assertLess(pbox[0], 0.2)
        self.assertGreater(pbox[2], 0.4)
        self.assertIsNotNone(crop)

    def test_saliency_sanity_check_offline(self) -> None:
        cfg = SavpConfig(saliency_backend="grid", max_slots=3)
        samples = [
            SimpleNamespace(id=f"VStarBench_{i}", benchmark="VStarBench", image=_make_test_image(), question="What is on the left?")
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_saliency_sanity_check(samples, cfg, Path(tmp), max_previews=2)
            self.assertEqual(rep["n_samples"], 3)
            self.assertEqual(rep["admit_hit_rate_pct"], 100.0)
            self.assertTrue((Path(tmp) / "saliency_check_report.json").is_file())
            self.assertTrue((Path(tmp) / "saliency_check_summary.md").is_file())
            self.assertEqual(len(list((Path(tmp) / "saliency_previews").glob("*.png"))), 2)

    def test_sink_mad_detector_and_span_compaction_protects_bos(self) -> None:
        # 16 image patches: patches 2 and 11 have tiny Value norms and low saliency
        v_norms = np.array([1.0, 1.02, 0.05, 0.98, 1.01, 0.99, 1.03, 0.97, 1.00, 1.01, 0.99, 0.02, 1.02, 0.98, 1.00, 1.01])
        sal = np.array([0.8, 0.9, 0.1, 0.7, 0.85, 0.6, 0.2, 0.3, 0.4, 0.95, 0.2, 0.05, 0.8, 0.7, 0.6, 0.5])
        mask = detect_visual_sinks_mad(value_norms=v_norms, saliency_flat=sal, mad_k=2.5, max_drop_frac=0.25)
        self.assertTrue(bool(mask[2]))
        self.assertTrue(bool(mask[11]))
        self.assertFalse(bool(mask[1]))  # foreground protected

        # Span compaction must never drop index 0 (<BOS>) even if passed
        st = SpanTracker(
            total_len=8,
            regions={
                "system": [0],
                "image_orig": [1, 2, 3, 4],
                "question": [5, 6],
                "template": [7],
                "cot_think": [],
                "cot_answer": [],
                "injected_image": [],
                "injected_other": [],
            },
            image_orig_runs=[[1, 2, 3, 4]],
        )
        mapping = compact_cache_and_spans(None, st, [0, 2])
        self.assertIn(0, mapping)  # index 0 preserved!
        self.assertNotIn(2, mapping)
        self.assertEqual(st.total_len, 7)
        self.assertEqual(st.regions["image_orig"], [1, 2, 3])
        verify_cache_span_invariant(None, st)

    def test_savp_analysis_plugin_generates_tables_and_hub_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recs = [
                {
                    "id": "s1", "benchmark": "VStarBench", "category": "direct", "kind": "mcq",
                    "gold": "A", "condition": "baseline", "method": "savp_cot", "model": "Qwen3-VL",
                    "score": 0.0, "pred": "B", "has_think_end": True, "truncated": False,
                    "issue_aware": False, "input_tokens": 100, "generated_tokens": 200, "elapsed_s": 5.0,
                    "early_stopped": False, "triggers_fired": 0, "static_crops_mounted": 0,
                    "dynamic_crops_mounted": 0, "context_resets": 0, "context_tokens_pruned": 0,
                    "sink_dropped_frac": 0.0, "mrope_reanchors": 0, "apcd_applied_steps": 0,
                    "apcd_flip_argmax_steps": 0,
                },
                {
                    "id": "s1", "benchmark": "VStarBench", "category": "direct", "kind": "mcq",
                    "gold": "A", "condition": "stage4_full", "method": "savp_cot", "model": "Qwen3-VL",
                    "score": 1.0, "pred": "A", "has_think_end": True, "truncated": False,
                    "issue_aware": False, "input_tokens": 160, "generated_tokens": 110, "elapsed_s": 4.8,
                    "early_stopped": True, "triggers_fired": 1, "static_crops_mounted": 1,
                    "dynamic_crops_mounted": 1, "context_resets": 1, "context_tokens_pruned": 14,
                    "sink_dropped_frac": 0.12, "mrope_reanchors": 0, "apcd_applied_steps": 2,
                    "apcd_flip_argmax_steps": 1,
                },
            ]
            (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = get_analysis("savp")(SummaryConfig(root=str(root), plots=False))

            report_dir = Path(summary["report_dir"])
            self.assertTrue((report_dir / "savp_metrics_table.md").is_file())
            self.assertTrue((report_dir / "hub_upload" / "savp_metrics_table.md").is_file())
            self.assertTrue((report_dir / "hub_upload" / "MANIFEST.txt").is_file())
            self.assertTrue(summary["savp_breakdown"]["stage4_full"]["within_120_redline"])
            self.assertLessEqual(summary["savp_breakdown"]["stage4_full"]["latency_ratio"], 1.20)


@unittest.skipUnless(_HAS_TORCH, "torch not installed")
class TestSavpTorchMockEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        import torch
        from vreason.core.models.spec import spec_for
        from vreason.savp.engine import Qwen3VLSavpEngine

        # Reuse the mock Qwen3-VL builder from tests/test_naive.py
        with patch.object(sys, "path", [str(REPO_ROOT / "tests"), *sys.path]):
            from test_naive import _build_mock_qwen3vl_components

        MiniModel, MiniProc, _ = _build_mock_qwen3vl_components(torch)
        spec = spec_for("Qwen3-VL-8B-Thinking")
        self.engine = Qwen3VLSavpEngine(MiniModel(), MiniProc(), spec, device="cpu")

    def test_apcd_blind_pass_masks_image_without_growing_main_cache(self) -> None:
        cfg = load_experiment_config(overrides={
            "diag": {"trace_attention": False},
            "savp": {"apcd_beta": 0.0},  # Always execute the blind forward.
        })
        # Force </think>, one answer token, then EOS. Keep both real LM forwards.
        with patch("vreason.savp.engine._sample_next_token", side_effect=[254, 30, 255]):
            res = self.engine.generate(
                question="What color?", images=[_make_test_image()], cfg=cfg,
                condition="apcd_only", max_new_tokens=4,
            )
        self.assertEqual(res.extra_metrics["apcd_applied_steps"], 2)
        masks = self.engine.model.language_model.recorded_masks
        self.assertEqual(len(masks), 5)  # prefill, then two full/blind pairs
        for step in range(2):
            full, blind = masks[1 + 2 * step : 3 + 2 * step]
            expected_len = res.diag.input_tokens + step + 1
            self.assertEqual(full.shape[-1], expected_len)
            self.assertEqual(blind.shape, (1, 1, 1, expected_len))
            self.assertEqual((blind[0, 0, 0] < 0).nonzero().flatten().tolist(), [3, 4, 5, 6])

    def test_engine_stage1_to_stage4_invariants(self) -> None:
        cfg = load_experiment_config(
            REPO_ROOT / "configs" / "savp" / "stage4_full_ablation.json",
            overrides={
                "diag": {"trace_attention": True, "attn_every": 4, "save_spatial_maps": False},
                "savp": {
                    "saliency_backend": "grid",
                    "warmup_tokens": 4,
                    "min_think_tokens": 8,
                    "min_trigger_gap": 4,
                    "stop_window": 4,
                    "sink_value_layers": [0, 1],
                },
            },
        )
        img = _make_test_image(128, 128)
        for cond in ("baseline", "stage1_ctrl", "stage2_static", "stage3_full", "stage4_full"):
            res = self.engine.generate(
                question="What color is the square?",
                images=[img],
                cfg=cfg,
                condition=cond,
                max_new_tokens=20,
            )
            self.assertGreater(res.diag.generated_tokens, 0)
            self.assertLess(
                res.diag.attention_summary.get("shallow", {}).get("image_orig", 0.0) + 1.0,
                2.5,
            )


if __name__ == "__main__":
    unittest.main()
