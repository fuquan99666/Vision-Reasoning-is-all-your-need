import unittest
from dataclasses import replace

from PIL import Image

from vreason.savp.config import SavpConfig
from vreason.savp.replay import ReplaySchedule
from vreason.savp.retrieval import Proposal
from vreason.savp.static_pool import CropPlan
from vreason.savp.views import build_views, choose_view


class TestViews(unittest.TestCase):
    def test_budget(self):
        for only, delta in [(True, 102), (False, 114)]:
            for free in (delta+4, delta+5):
                s = ReplaySchedule(10, entropy_threshold=2, global_tokens=100, global_only=only)
                ok = s.after_commit(36, thinking=True, next_z=3, remaining_context=free,
                                    remaining_generation=5)
                self.assertEqual(ok, free == delta+5)
                if ok:
                    with self.assertRaises(ValueError):
                        s.confirm(36, delta-1)
                    s.confirm(36, delta)
                else:
                    self.assertEqual(s.skip_reason, 'context_limit')
        s = ReplaySchedule(0, global_tokens=100, global_only=True)
        self.assertFalse(s.after_commit(31, thinking=True, remaining_context=200, remaining_generation=1))
        self.assertEqual(s.skip_reason, 'no_crop')

    def test_edges_and_limits(self):
        im = Image.linear_gradient("L").convert("RGB")
        target = Proposal(0, (.8, .8, 1, 1), 'bag', 'gdino', .9)
        plan = CropPlan(im.size, 64, 'accepted', (target,), (176,176,256,256), (128,128), 32)
        def build(p):
            return build_views(im, p, p.slot(im).crop_img, SavpConfig())
        views = build(plan)
        self.assertEqual(set(views), {'A', 'detail', 'context'})
        self.assertEqual(views['context'][0], (136,136,256,256))
        for box, crop in views.values():
            self.assertEqual(box[2:], (256,256))
            self.assertEqual(crop.size, plan.output_size)
        self.assertNotIn('detail', build(replace(plan, output_size=(320,320))))
        self.assertEqual(list(build(replace(plan, selected=(target,target)))), ['A'])

    def test_route(self):
        q = 'What is the color of the suitcase?'
        views = dict(A=None, context=None, detail=None)
        for text, expected in [('A person walking with the suitcase.', 'context'),
                               ('What is the color? The options are blue, green.', 'detail'),
                               ('The options are texture, logo.', 'A'),
                               ('The color is clear. So the answer is', 'A')]:
            self.assertEqual(choose_view(views, text, q)[0], expected)
        self.assertEqual(choose_view({'A': None}, 'A person holding the suitcase.', q)[0], 'A')
