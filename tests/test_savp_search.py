import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.evidence_query import Request, parse_reply, request_for
from vreason.savp.reground import reground, search_windows
from vreason.savp.retrieval import Proposal
from vreason.savp.static_pool import CropPlan
from vreason.savp.views import compressed_global
from vreason.savp.config import SavpConfig


class DynamicSearchTest(unittest.TestCase):
    question = "What is the material of the stool?\n(A) steel\n(B) bamboo"
    image = Image.new('RGB', (1000, 600))

    def test_query_and_branch(self):
        spec = QuestionEvidenceParser().parse(self.question)
        req = request_for(spec, self.question, "Maybe part of a boat. The options are steel, bamboo.")
        self.assertEqual(req.query, 'stool part of boat')
        self.assertEqual(request_for(spec, self.question, 'steel stool', static=True).query, 'stool')
        valid = '{"target":"stool","context":"boat","relation":"near","need":"identify"}'
        self.assertTrue(parse_reply(valid, req, self.question)[1])
        for value in ['not json', '[]', valid.replace('boat', 'steel'), valid.replace('boat', 'bamboo'),
                      valid.replace('stool', 'chair'), valid.replace('near', 'left')]:
            self.assertEqual(parse_reply(value, req, self.question), (req, False))

    def test_budget(self):
        for b in (256,512):
            img = compressed_global(self.image, b, 32)
            self.assertLessEqual(img.width*img.height, b*32**2)
            self.assertEqual((img.width%32,img.height%32), (0,0))

    def test_windows(self):
        from vreason.savp.retrieval import EvidenceRetriever
        expert = EvidenceRetriever(SavpConfig())
        expert.similarities = Mock(return_value=np.arange(26).reshape(13,2))
        windows = search_windows(expert, self.image, SimpleNamespace(box=(0,0,125,100)),
                                 Request('stool', 'boat', 'near'))
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0], ((0,0,188,150),'local'))
        self.assertEqual(windows[1][1], 'context')

    @patch('vreason.savp.reground.search_windows', return_value=[((500,0,1000,600),'global')])
    @patch('vreason.savp.reground.rerank')
    def test_remap_duplicate_and_rejection(self, rank, windows):
        from dataclasses import replace
        spec = QuestionEvidenceParser().parse(self.question)
        expert, planner = Mock(cfg=SavpConfig()), Mock()
        old = Proposal(0, (.1,.1,.3,.4), 'stool', 'gdino', .7, rank=.7)
        plan = CropPlan(self.image.size, 1000, 'accepted', (old,), (100,60,300,240), (256,256), 64)
        expert._detect.return_value = [SimpleNamespace(bbox=(.5,.1,.9,.4), score=.9)]
        planner.build.return_value = replace(plan, box=(750,60,950,240))
        def run():
            return reground(expert, planner, self.image, spec, plan, [], Request('stool'))
        rank.side_effect = lambda e,i,rows,s,r: [old, replace(rows[1], rank=.8)]
        new, trace = run()
        self.assertEqual(new.box, (750,60,950,240))
        self.assertEqual(trace['candidates'][0]['box'], (.75,.1,.95,.4))
        for candidate, reason in [(replace(old, rank=.9), 'duplicate'),
                                  (replace(old, box=(.7,.1,.9,.4), rank=.4), 'weaker_role')]:
            rank.side_effect = None
            rank.return_value = [old, candidate]
            new, trace = run()
            self.assertIsNone(new)
            self.assertEqual(trace['trials'][0]['reason'], reason)

    def test_branch_isolation(self):
        import torch
        from vreason.savp.evidence_query import model_request

        engine = Mock()
        engine._core.rope_deltas = torch.tensor([15])
        previous = engine._core.rope_deltas
        engine.processor.apply_chat_template.return_value = 'prompt'
        engine._build_inputs.return_value = dict(input_ids=torch.tensor([[3,4]]))
        engine.model.generate.return_value = torch.tensor([[3,4,5]])
        engine.tokenizer.decode.return_value = 'boat","relation":"near","need":"identify"}'
        req = Request('stool')
        gen = SimpleNamespace(max_pixels=1024, min_pixels=32)
        result, meta = model_request(engine, self.image, self.question, 'A boat.', req, gen)
        self.assertEqual(result.query, 'stool near boat')
        self.assertEqual(meta['tokens'], 1)
        self.assertEqual(engine.model.generate.call_args.kwargs['max_new_tokens'], 48)
        self.assertIs(engine._core.rope_deltas, previous)
        engine.model.generate.side_effect = ValueError('branch failed')
        with self.assertRaises(ValueError):
            model_request(engine, self.image, self.question, '', req, gen)
        self.assertIs(engine._core.rope_deltas, previous)

    def test_semantic_cosine_and_ties(self):
        import torch
        from vreason.savp.semantic_pool import SemanticPool

        expert, model, proc = Mock(), Mock(), Mock(return_value={})
        expert._load_siglip.return_value = (proc, model, 'cpu')
        model.get_image_features.return_value = torch.tensor([[10., 0.],[0., 1.]])
        views = {'context': (None,self.image), 'A': (None,self.image)}
        pool = SemanticPool(expert, views)
        for vec, winner in [([1.,0.], 'context'), ([2.,2.], 'A'), ([0.,1.], 'A')]:
            model.get_text_features.return_value = torch.tensor([vec])
            self.assertEqual(pool.select('stool')[0], winner)
        self.assertEqual(model.get_image_features.call_count, 1)
