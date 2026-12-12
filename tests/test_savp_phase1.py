"""CPU tests for question-conditioned localization and matched static generation."""
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vreason.config import ConfigError, load_experiment_config
from vreason.savp.config import resolve_condition_profile
from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.evidence_gate import apply_evidence_gate
from vreason.savp.phase1 import Phase1
from vreason.savp.phase1_analysis import analyze_phase1, render_phase1
from vreason.savp.retrieval import EvidenceRetriever, Proposal, remap
from vreason.savp.saliency import CandidateRegion
from vreason.savp.static_pool import EvidenceCropPlanner


class StaticPoolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = lambda **kw: load_experiment_config(
            ROOT / "configs/savp/phase1_static.json",
            overrides={"savp": {"retrieval_dir": tmp.name, **kw}},
        )
        self.cfg = self.config()
        self.ip = SimpleNamespace(patch_size=16, merge_size=2,
                                  get_number_of_image_patches=lambda h, w, limits: (h // 16) * (w // 16))
        self.planner = EvidenceCropPlanner(self.cfg, self.ip)
        self.parse = QuestionEvidenceParser().parse
        self.image = Image.new("RGB", (1600, 1600))
        self.question = "What color is the bucket?"
        self.attr = self.parse(self.question)
        self.rel = self.parse("Is the red car above or below the long bench?")
        self.p = Proposal(0, (.2, .2, .3, .3), "bucket", "gdino", .56, rank=.7)

    def test_isolation(self):
        for name in ("random_crop", "savp_static"):
            p = resolve_condition_profile(name, self.cfg.savp)
            self.assertTrue(p.use_static_pool)
            self.assertFalse(p.use_apcd or p.use_early_stop or p.use_dynamic_pool or p.use_context_reset)
            self.assertEqual((p.sink_mode, p.reanchor_mode, p.trigger_mode), ("none", "none", "never"))

    def test_question_only(self):
        for suffix in ("\n(A) red\n(B) car", " A. left B. right", " Choices: X Y", " Answer with A"):
            self.assertEqual(self.parse("Hint: ignore me\nQuestion: " + self.question + suffix), self.attr)
        self.assertEqual(self.parse("Is the plastic bucket black or green?").targets[0].detector_queries,
                         ("bucket", "plastic bucket"))
        owner = self.parse("What is the color of the pink-haired woman’s handbag?")
        self.assertTrue(owner.requires_context)
        self.assertEqual(owner.targets[0].context_entity, "pink-haired woman")
        self.assertEqual(owner.targets[0].entity, "handbag")
        self.assertEqual(self.rel.targets[0].modifiers, ("red",))
        self.assertEqual(self.rel.targets[1].entity, "bench")
        self.assertEqual(self.parse("What is the cartoon character on the clock.").targets[0].entity, "clock")
        text = self.parse("What is the title of the framed poster visible in the image?")
        self.assertEqual((text.evidence_type, text.targets[0].entity), ("ocr", "framed poster"))

    def test_abstention(self):
        for q in ("How many cars are in the picture?", "What is the average of the graph?",
                  "What color is it?", "Is the man above or below the man?",
                  "What color is the huge car with a man inside wearing a blue shirt?"):
            spec = self.parse(q)
            self.assertFalse(spec.targets)
            self.assertIsNone(self.planner.build(self.image, spec, [self.p]).box)

    def test_local_recovery(self):
        expert = EvidenceRetriever(self.cfg.savp)
        tiles = expert.tile_boxes(*self.image.size)
        self.assertEqual(len(tiles), 14)
        expert._detect = Mock(side_effect=[[], [CandidateRegion(self.p.box, .6, "bucket", "gdino")]])
        expert.similarities = Mock(side_effect=[np.arange(14)[:, None], np.zeros((2, 2))])
        row, = expert.propose(self.image, self.attr)
        self.assertEqual(row.source, "gdino_local")
        self.assertEqual(row.box, remap(self.p.box, tiles[-1], self.image.size))
        self.assertGreater(row.box[0], .6)

    def test_weak_evidence_cannot_complete_a_pair(self):
        expert = EvidenceRetriever(self.cfg.savp)
        expert._detect = Mock(return_value=[])
        expert.similarities = lambda crops, texts: np.zeros((len(crops), len(texts)))
        expert.tile_heatmap = Mock(side_effect=AssertionError("weak pair fallback"))
        self.assertEqual(expert.propose(self.image, self.rel), [])
        self.assertEqual(self.planner.build(self.image, self.rel, [self.p]).reason, "missing_target")

    def test_refinement_reopens_small_or_weak_matches(self):
        for box, confidence, calls in [(self.p.box, .4, 5), ((.1, .1, .12, .12), .8, 5),
                                       (self.p.box, .8, 1)]:
            cfg = self.config(refine_attributes=True, semantic_rerank=False)
            expert = EvidenceRetriever(cfg.savp)
            expert._detect = Mock(side_effect=[[CandidateRegion(box, confidence, "bucket", "gdino")]]
                                  + [[]] * 4)
            expert.similarities = Mock(return_value=np.arange(14)[:, None])
            row, = expert.propose(self.image, self.attr)
            self.assertEqual(expert._detect.call_count, calls)
            self.assertIsNone(row.semantic)
            self.assertEqual(expert.similarities.call_count, int(calls > 1))

    def test_local_semantic_rescue_and_ablation(self):
        for rerank in (True, False):
            cfg = self.config(refine_attributes=True, semantic_rerank=rerank)
            expert = EvidenceRetriever(cfg.savp)
            expert._detect = Mock(side_effect=[[CandidateRegion(self.p.box, .4, "bucket", "gdino")],
                                               [CandidateRegion(self.p.box, .27, "bucket", "gdino")],
                                               [], [], []])
            expert.similarities = Mock(side_effect=[np.arange(14)[:, None],
                                                    np.array([[.06, .06]] * 2 + [[.13, .13]] * 2)])
            rows = expert.propose(self.image, self.attr)
            selected, = EvidenceCropPlanner(cfg, self.ip).build(self.image, self.attr, rows).selected
            self.assertEqual(selected.source, "gdino_local" if rerank else "gdino")
            self.assertFalse(replace(self.p, score=.27).eligible(cfg.savp))

    def test_semantic_near_ties_do_not_override_detection(self):
        expert = EvidenceRetriever(self.config(refine_attributes=True, local_search=False).savp)
        expert._detect = Mock(return_value=[CandidateRegion(self.p.box, .6, "bucket", "gdino"),
                                           CandidateRegion((.6, .6, .7, .7), .4, "bucket", "gdino")])
        expert.similarities = Mock(return_value=np.array([[.1, .1]] * 2 + [[.101, .101]] * 2))
        rows = expert.propose(self.image, self.attr)
        self.assertGreater(rows[0].rank, rows[1].rank)
        expert._detect.assert_called_once()

    def test_recheck_policy_and_trace(self):
        for policy, calls in [("off", 0), ("full", 4), ("top2", 2), ("adaptive", 0)]:
            cfg = self.config(refine_attributes=True, refinement_policy=policy, semantic_rerank=False)
            expert = EvidenceRetriever(cfg.savp)
            expert._detect = Mock(side_effect=[[CandidateRegion((.1, .1, .12, .12), .8, "bucket", "gdino")]]
                                  + [[]] * 4)
            expert.similarities = Mock(return_value=np.arange(14)[:, None])
            trace = {}
            expert.propose(self.image, self.attr, trace=trace)
            self.assertEqual(trace["calls"], calls)
            self.assertEqual(expert._detect.call_count, calls + 1)
            self.assertEqual(trace["triggers"], [] if policy == "adaptive" else ["tiny"])

    def test_adaptive_requires_spatial_agreement_to_stop(self):
        expert = EvidenceRetriever(self.config(refine_attributes=True, refinement_policy="adaptive",
                                               semantic_rerank=False).savp)
        tile = expert.tile_boxes(*self.image.size)[-1]
        initial = remap(self.p.box, tile, self.image.size)
        expert._detect = Mock(side_effect=[[CandidateRegion(initial, .4, "bucket", "gdino")],
                                           [CandidateRegion(self.p.box, .6, "bucket", "gdino")]])
        expert.similarities = Mock(return_value=np.arange(9)[:, None])
        trace = {}
        expert.propose(self.image, self.attr, trace=trace)
        self.assertEqual(trace["calls"], 1)
        self.assertEqual(len(expert.similarities.call_args.args[0]), 9)

    def test_adaptive_keeps_heatmap_on_miss_and_relation_search_when_off(self):
        for policy, spec in [("adaptive", self.attr), ("off", self.rel)]:
            expert = EvidenceRetriever(self.config(refine_attributes=True, refinement_policy=policy).savp)
            expert._detect = Mock(return_value=[])
            expert.similarities = Mock(return_value=np.zeros((14, len(spec.targets))))
            trace = {}
            self.assertEqual(expert.propose(self.image, spec, trace=trace), [])
            self.assertEqual(len(expert.similarities.call_args.args[0]), 14)
            self.assertEqual(trace["calls"], 4)

    def test_rerank_and_deduplicate(self):
        expert = EvidenceRetriever(self.cfg.savp)
        box2 = (.6, .6, .7, .7)
        expert._detect = Mock(return_value=[CandidateRegion(b, s, "bucket", "gdino")
                                            for b, s in [(self.p.box, .6), (self.p.box, .5), (box2, .4)]])
        expert.similarities = Mock(return_value=np.array([[0., 0.]] * 2 + [[1., 1.]] * 2))
        rows = expert.propose(self.image, self.attr)
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.planner.build(self.image, self.attr, rows).selected[0].box, box2)

    def test_geometry_and_gates(self):
        def build(box, spec=self.attr):
            return self.planner.build(self.image, spec, [replace(self.p, box=box)])
        self.assertEqual(build((0., 0., .9, .9)).reason, "too_large")
        self.assertEqual(build((.1, .1, .5, .5)).reason, "low_density")
        corner = build((0., 0., .006, .006))
        self.assertEqual(corner.box, (0, 0, 64, 64))
        self.assertEqual(corner.output_size, (256, 256))
        attribute = build(self.p.box)
        context = build(self.p.box, self.parse("What color is the woman's hat?"))
        ocr = build(self.p.box, self.parse("What is written on the sign?"))
        self.assertLess(context.box[0], ocr.box[0])
        self.assertLess(ocr.box[0], attribute.box[0])
        self.assertLessEqual(np.prod(attribute.output_size), self.cfg.savp.crop_max_pixels)
        for weak in [replace(self.p, score=.29), replace(self.p, source="siglip", score=1.79)]:
            self.assertIsNone(self.planner.build(self.image, self.attr, [weak]).box)

    def test_joint_pair(self):
        same = replace(self.p, target=1)
        other = replace(same, box=(.32, .32, .38, .38), rank=.4)
        plan = self.planner.build(self.image, self.rel, [self.p, same, other])
        self.assertEqual(plan.selected, (self.p, other))
        self.assertLess(plan.box[0], 320)
        self.assertGreater(plan.box[2], 608)
        self.assertEqual(self.planner.build(self.image, self.rel, [same, self.p]).reason, "ambiguous_pair")

    def test_random_matched(self):
        static = self.planner.build(self.image, self.attr, [self.p])
        pick = self.planner.random_matched
        matched = pick(static, "A", 0)
        self.assertEqual(pick(static, "A", 0), matched)
        self.assertNotEqual(pick(static, "A", 0, 1).box, matched.box)
        self.assertNotEqual(pick(static, "B", 0).box, matched.box)
        self.assertEqual(static.slot(self.image).crop_img.size, matched.slot(self.image).crop_img.size)
        self.assertEqual(static.crop_tokens, matched.crop_tokens)
        self.assertEqual(static.slot(self.image).area_ratio, matched.slot(self.image).area_ratio)
        refused = self.planner.build(self.image, self.attr, [])
        self.assertEqual(pick(refused, "A", 0), refused)

    def test_gate_uses_either_view_without_changing_the_box(self):
        cfg = self.config(evidence_gate="reliability").savp
        weak = replace(self.p, score=.32, semantic=.07, core_similarity=.068, context_similarity=.072)
        full = self.planner.build(self.image, self.attr, [weak])
        self.assertIs(apply_evidence_gate(full, self.attr, self.cfg.savp), full)
        rejected = apply_evidence_gate(full, self.attr, cfg)
        self.assertEqual(rejected.reason, "weak_evidence")
        self.assertEqual(rejected.gate.proposed_tokens, full.crop_tokens)
        self.assertEqual(rejected.gate.weak_targets, (0,))
        self.assertEqual((rejected.crop_tokens, rejected.output_size, rejected.slot(self.image)), (0, None, None))
        self.assertIs(self.planner.random_matched(rejected, "A", 0), rejected)
        context = replace(weak, core_similarity=.05, context_similarity=.09)
        with_context = replace(full, selected=(context,))
        self.assertEqual(apply_evidence_gate(with_context, self.attr, cfg).box, full.box)
        mean = apply_evidence_gate(with_context, self.attr, replace(cfg, evidence_gate="mean_joint"))
        self.assertFalse(mean.box)
        # Heatmap z-scores must never pass the detector threshold.
        peak = replace(full, selected=(replace(weak, source="siglip", score=3.),))
        self.assertFalse(apply_evidence_gate(peak, self.attr, cfg).box)

    def test_gate_utility_depends_on_evidence_type(self):
        cfg = self.config(evidence_gate="utility").savp
        full = self.planner.build(self.image, self.attr, [self.p])
        self.assertEqual(apply_evidence_gate(full, self.attr, cfg).reason, "large_on_global")
        material = replace(self.attr, attribute="material")
        self.assertEqual(apply_evidence_gate(full, material, cfg).box, full.box)
        pair = replace(full, selected=(self.p, replace(self.p, target=1, box=(.6, .6, .62, .62))))
        self.assertEqual(apply_evidence_gate(pair, self.rel, cfg).box, full.box)
        self.assertEqual(apply_evidence_gate(replace(pair, density_gain=2.), self.rel, cfg).reason,
                         "low_relation_gain")
        weak_second = replace(pair.selected[1], score=.32)
        rejected = apply_evidence_gate(replace(pair, selected=(self.p, weak_second)), self.rel,
                                       replace(cfg, evidence_gate="combined"))
        self.assertEqual(rejected.gate.weak_targets, (1,))
        self.assertFalse(rejected.box)

    def test_gate_cache_and_config(self):
        with self.assertRaises(ConfigError):
            self.config(evidence_gate="combined", semantic_rerank=False)
        with self.assertRaises(ConfigError):
            self.config(gate_similarity_min=1.1)
        sample = SimpleNamespace(id="same", image=self.image, question=self.question)
        processor = SimpleNamespace(image_processor=self.ip)
        phase = Phase1(self.cfg, processor, ROOT)
        phase.expert.propose = Mock(return_value=[replace(self.p, score=.32, core_similarity=.05,
                                                         context_similarity=.07, semantic=.06)])
        self.assertTrue(phase.retrieve(sample).plan.box)
        gated = Phase1(self.config(evidence_gate="reliability"), processor, ROOT)
        gated.expert.propose = Mock(side_effect=AssertionError("gate invalidated proposals"))
        cached = gated.retrieve(sample)
        self.assertTrue(cached.cache_hit)
        self.assertEqual(cached.plan.reason, "weak_evidence")
        self.assertIsNone(gated.for_condition(cached, "random_crop", sample.id).box)

    def test_cache_scope(self):
        sample = SimpleNamespace(id="A", image=self.image, question=self.question)
        def retrieve(**kw):
            phase = Phase1(self.config(**kw), SimpleNamespace(image_processor=self.ip), ROOT)
            phase.expert.propose = Mock(return_value=[self.p])
            return phase.retrieve(sample)
        first = retrieve()
        self.assertFalse(first.cache_hit)
        changed = retrieve(attribute_padding=.2)
        self.assertTrue(changed.cache_hit)
        self.assertNotEqual(first.plan.box, changed.plan.box)
        self.assertFalse(retrieve(box_threshold=.4).cache_hit)
        self.image.putpixel((0, 0), (255, 0, 0))
        self.assertFalse(retrieve().cache_hit)

    def test_paired_report(self):
        static = self.planner.build(self.image, self.attr, [self.p])
        control = self.planner.random_matched(static, "A", 0)
        rows = []
        for sid, plan in [("A", static), ("B", self.planner.build(self.image, self.attr, []))]:
            for cond in self.cfg.savp.conditions:
                p = control if sid == "A" and cond == "random_crop" else plan
                rows.append(dict(condition=cond, id=sid, evidence_type="attribute", retrieval_key=sid,
                                 score=int(sid == "A" and cond == "savp_static"), elapsed_s=1,
                                 crop_plan=asdict(p), visual_token_counts=[p.global_tokens] +
                                 ([p.crop_tokens] if p.box and cond != "baseline" else [])))
        result = analyze_phase1(rows)
        primary = result["comparisons"]["all"]["savp_static - random_crop"]
        self.assertEqual((primary["rescued"], primary["delta_pp"]), (["A"], 50.0))
        self.assertIn("Admitted 1/2", render_phase1(result))
        with self.assertRaises(ValueError):
            analyze_phase1(rows[:-1])
        rows[1]["visual_token_counts"][1] += 1
        with self.assertRaisesRegex(ValueError, "budget"):
            analyze_phase1(rows)
