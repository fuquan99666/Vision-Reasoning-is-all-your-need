import unittest
from types import SimpleNamespace

from vreason.savp.replay import FixedReplay


class FixedReplayTest(unittest.TestCase):
    def test_reflection(self):
        from vreason.savp.replay import ReflectionSignal, ReplaySchedule

        signal = ReflectionSignal()
        replay = ReplaySchedule(6, reflection=True)
        for step, piece in enumerate(["Wait, let me check. Let's look at the second image.",
                                      " Check", " the second image", " ag", "ain"]):
            request = replay.after_commit(step, thinking=True, remaining_context=18,
                                          remaining_generation=10, look_again=signal.feed(piece))
            self.assertEqual(request, step == 4)
        replay.confirm(4, 8)

    def test_entropy_signal(self):
        from vreason.savp.calibration import OnlineEntropyTracker
        from vreason.savp.config import SavpConfig

        tracker = OnlineEntropyTracker(SavpConfig())
        replay = FixedReplay(6, entropy_threshold=2.0)
        self.assertEqual(tracker.preview_z(10), 0)
        for step in range(32):
            tracker.observe(0, step)
        kwargs = dict(thinking=True, remaining_context=18, remaining_generation=10)
        self.assertFalse(replay.after_commit(31, next_z=tracker.preview_z(.16), **kwargs))
        tracker.observe(.16, 32)
        before = tracker.mu, tracker.sigma
        z = tracker.preview_z(1)
        self.assertEqual(before, (tracker.mu, tracker.sigma))
        self.assertTrue(replay.after_commit(32, next_z=z, **kwargs))
        replay.confirm(32, 8)
        self.assertFalse(replay.after_commit(33, next_z=z, **kwargs))

    def test_boundary(self):
        replay = FixedReplay(6)
        for step in range(32):
            request = replay.after_commit(step, thinking=True, remaining_context=18,
                                          remaining_generation=10)
            self.assertEqual(request, step == 31)
        self.assertIsNone(replay.inserted_step)
        with self.assertRaises(ValueError):
            replay.confirm(31, 6)
        replay.confirm(31, 8)
        with self.assertRaises(ValueError):
            replay.confirm(31, 8)
        self.assertFalse(replay.after_commit(32, thinking=True, remaining_context=20,
                                             remaining_generation=9))

    def test_skips(self):
        for tokens, thinking, context, generation, reason in [
            (0, True, 18, 10, 'no_crop'), (6, False, 18, 10, 'think_ended'),
            (6, True, 17, 10, 'context_limit'), (6, True, 18, 0, 'generation_limit')
        ]:
            with self.subTest(reason=reason):
                r = FixedReplay(tokens)
                self.assertFalse(r.after_commit(31, thinking=thinking, remaining_context=context,
                                                remaining_generation=generation))
                self.assertEqual(r.skip_reason, reason)
                self.assertEqual(r.signal_step, 31 if thinking else None)
                self.assertEqual(r.request_step, 31 if tokens and thinking else None)
                self.assertIsNone(r.inserted_step)

    def test_cpu_incremental_deepstack(self):
        import torch
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
        from vreason.savp.engine import Qwen3VLSavpEngine

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(0)
            cfg = Qwen3VLTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                    num_hidden_layers=3, num_attention_heads=2,
                                    num_key_value_heads=2, head_dim=16,
                                    rope_scaling={'rope_type': 'default', 'mrope_section': [3, 3, 2]})
            model = SimpleNamespace(model=Qwen3VLTextModel(cfg).eval(),
                                    lm_head=torch.nn.Linear(32, 64, bias=False),
                                    config=SimpleNamespace(vision_start_token_id=1, vision_end_token_id=2))
            engine = Qwen3VLSavpEngine(model, SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=0)),
                                        SimpleNamespace(image_token_id=3), device='cpu')
            self.assertTrue(engine._accepts_deepstack)
            slot = SimpleNamespace(image_embeds=torch.randn(6, 32), grid_thw=(1, 4, 6),
                                   deepstack_embeds=[torch.randn(6, 32) for _ in range(2)])
            emb, pos, end, mask, ds, indices, _ = engine._build_visual_mount_chunk(
                slots=[slot], cue_text='', start_rope_pos=37)
            self.assertEqual(indices, list(range(1, 7)))
            self.assertEqual(end, 42)
            self.assertEqual(pos[:, 0].tolist(), [
                [37,38,38,38,38,38,38,41], [37,38,38,38,39,39,39,41],
                [37,38,39,40,38,39,40,41]])
            # Original A + 32 committed text tokens, then A again at a new position.
            prefix = torch.cat([emb, torch.randn(1, 32, 32)], 1)
            prefix_pos = torch.cat([pos - 37, torch.arange(5, 37).expand(3, 1, -1)], 2)
            prefix_mask = torch.cat([mask, torch.zeros(1, 32, dtype=torch.bool)], 1)
            forward = engine._forward_lm_chunk
            _, cache = forward(inputs_embeds=prefix.clone(), position_ids=prefix_pos,
                               past_key_values=None, kv_len=0, visual_pos_masks=prefix_mask,
                               deepstack_visual_embeds=ds)
            self.assertEqual(cache.get_seq_length(), 40)
            actual, cache = forward(inputs_embeds=emb.clone(), position_ids=pos, past_key_values=cache,
                                    kv_len=40, visual_pos_masks=mask, deepstack_visual_embeds=ds)
            self.assertEqual(cache.get_seq_length(), 48)
            expected, _ = forward(inputs_embeds=torch.cat([prefix, emb], 1),
                                  position_ids=torch.cat([prefix_pos, pos], 2),
                                  past_key_values=None, kv_len=0,
                                  visual_pos_masks=torch.cat([prefix_mask, mask], 1),
                                  deepstack_visual_embeds=[x.repeat(2, 1) for x in ds])
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_engine_against_full_multimodal_forward(self):
        from unittest.mock import Mock, patch
        import torch
        from PIL import Image
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from vreason.config import load_experiment_config
        from vreason.savp.engine import Qwen3VLSavpEngine
        from vreason.savp.retrieval import Proposal
        from vreason.savp.static_pool import CropPlan

        cfg = load_experiment_config(overrides={'diag': {'trace_attention': False}, 'savp': {'replay_verify': True}})
        config = Qwen3VLConfig(
            image_token_id=3, vision_start_token_id=1, vision_end_token_id=2, video_token_id=4,
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=2, head_dim=16,
                             num_key_value_heads=2, rope_scaling={'rope_type': 'default',
                                                                 'mrope_section': [3, 3, 2]}),
            vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
                               patch_size=2, out_hidden_size=32, num_position_embeddings=16,
                               deepstack_visual_indexes=[0, 1]))
        tok = Mock(eos_token_id=63, return_value=SimpleNamespace(input_ids=[50]))
        tok.convert_tokens_to_ids.side_effect = lambda t: 50 if t == '</think>' else None
        tok.decode.side_effect = lambda ids, **kw: ''.join('</think>' if i == 50 else 'x' for i in ids)
        image = Image.new('RGB', (16, 16))
        plan = CropPlan(image.size, 4, 'accepted', (Proposal(0, (0,0,1,1), 'a', 'test', .9),),
                        (0,0,8,8), (8,8), 4)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(3)
            model = Qwen3VLForConditionalGeneration(config).eval()
            engine = Qwen3VLSavpEngine(model, Mock(tokenizer=tok), SimpleNamespace(image_token_id=3), 'cpu')
            pixels = torch.randn(32, 24)
            block = [1, 3, 3, 3, 3, 2]
            def inputs(count, replay=False):
                ids = [10] + block * count + [11]
                if replay:
                    ids += [12]*32 + block
                    count += 1
                return dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                            image_grid_thw=torch.tensor([[1,4,4]]*count),
                            pixel_values=torch.cat([pixels[:16*count], pixels[16:]]) if replay else pixels[:16*count])

            def run(condition, crop, length):
                engine._build_inputs = Mock(return_value=inputs(2 if crop.box else 1))
                with patch('vreason.savp.engine._sample_next_token', side_effect=[12]*length+[50,13,63]) as sample:
                    result = engine.generate(question='test', images=[image], cfg=cfg, condition=condition,
                                             crop_plan=crop, max_new_tokens=40)
                return result, [call.args[0] for call in sample.call_args_list]

            trace = []
            def capture(m, a, kw):
                trace.append((kw["inputs_embeds"].clone(), kw["position_ids"].clone()))
            model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
            static, baseline = run('savp_static', plan, 32)
            trace.clear()
            dynamic, logits = run('replay_fixed', plan, 32)
            self.assertEqual(dynamic.extra_metrics['replay']['inserted_step'], 31)
            self.assertEqual(dynamic.diag.injection_events[0]['image_span'], [47,51])
            torch.testing.assert_close(logits[:32], baseline[:32])
            model.model.rope_deltas = None
            reference = model(**inputs(2, True), use_cache=False).logits[:, -1]
            for j in (0,1):
                v = torch.cat([x[j] for x in trace[:34]],dim=j+1)
                torch.testing.assert_close(v, trace[-1][j])
            check = dynamic.diag.injection_events[0]["verification"]
            self.assertTrue(check["same_argmax"])
            self.assertLess(check["total_variation"], 1e-5)
            torch.testing.assert_close(logits[32], reference, atol=1e-5, rtol=1e-5)
            self.check_records(static, dynamic)
            full_cfg = load_experiment_config(overrides={'diag': {'trace_attention': False},
                'savp': {'replay_verify': True, 'replay_recompute': True}})
            cfg = full_cfg
            rebuilt, full_logits = run('replay_fixed', plan, 32)
            self.check_records(static, rebuilt)
            # Two image blocks after the identical text prefix, compared with a
            # separately composed native multimodal sequence.
            def preprocess(images, **kw):
                rows = [pixels[:16] if im is image else pixels[16:] for im in images]
                return dict(pixel_values=torch.cat(rows), image_grid_thw=torch.tensor([[1,4,4]]*len(rows)))
            engine.processor.image_processor.side_effect = preprocess
            with patch('vreason.savp.engine.OnlineEntropyTracker.preview_z', return_value=3.0):
                joint, scores = run('replay_joint', plan, 32)
            event = joint.diag.injection_events[0]
            self.assertEqual(event['image_spans'], [[47,51], [53,57]])
            self.assertEqual(event['views'], ['G', 'A'])
            ids = torch.tensor([[10]+block*2+[11]+[12]*32+block*2])
            model.model.rope_deltas = None
            expected = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                             image_grid_thw=torch.tensor([[1,4,4]]*4),
                             pixel_values=pixels.repeat(2,1), use_cache=False).logits[:, -1]
            torch.testing.assert_close(scores[32], expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(full_logits[32], reference, atol=1e-5, rtol=1e-5)
            for crop, length, reason in [(plan, 31, 'think_ended'),
                                          (CropPlan(image.size, 4, 'missing_target'), 33, 'no_crop')]:
                fallback, actual = run('replay_fixed', crop, length)
                _, expected = run('savp_static', crop, length)
                self.assertEqual(fallback.extra_metrics['replay']['skip_reason'], reason)
                self.assertFalse(fallback.diag.injection_events)
                torch.testing.assert_close(actual, expected)

    def check_records(self, static, dynamic):
        from copy import deepcopy
        from scripts.savp_check_replay import summarize

        crop = dict(rgb_sha256=static.extra_metrics['crop_rgb_sha256'], tokens=4,
                    box=[0, 0, 8, 8], size=[8, 8])
        manifest = {'test': dict(id='test', question='test', gate='accepted', crop=crop)}
        rows = []
        for run in (static, dynamic):
            diag = run.diag
            rows.append(dict(run.extra_metrics, id='test', question='test', pred='A', score=1,
                             condition=run.extra_metrics['savp_condition'], input_tokens=diag.input_tokens,
                             generated_tokens=diag.generated_tokens, output=diag.output_text,
                             think_end_step=diag.think_end_step, injection_events=diag.injection_events,
                             n_injections=len(diag.injection_events), truncated=False, unparsed=False,
                             crop_plan=dict(reason='accepted', box=crop['box'], output_size=crop['size'])))
        refs = {'test': dict(rows[0], expected_e3=True)}
        self.assertEqual(summarize(rows, manifest, refs, True)['inserted'], 1)
        for key, value in [('prefix_token_ids', [0]*32), ('injection_events', []),
                           ('replay_visual_tokens', 8), ('crop_rgb_sha256', 'bad')]:
            invalid = deepcopy(rows)
            invalid[1][key] = value
            with self.assertRaises(ValueError):
                summarize(invalid, manifest, refs, True)
        with self.assertRaises(ValueError):
            summarize(rows[:1], manifest, refs, True)
