"""Inspect CPU views and plan exact-path reuse from E2 prefixes, without scoring."""
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer

from scripts.savp_gate_dev45 import CONFIG, ROOT, keyed, read
from scripts.savp_prepare_replay import OUT, SMOKE
from vreason.config import load_experiment_config
from vreason.savp.retrieval import Proposal
from vreason.savp.static_pool import CropPlan
from vreason.savp.views import build_views, choose_view

POOL = OUT.parent / 'pool'


def prepare():
    cfg = load_experiment_config(CONFIG)
    tokenizer = Tokenizer.from_file('models/Qwen3-VL-8B-Thinking/tokenizer.json')
    samples = {'VStarBench_'+str(r['question_id']): r for r in read(ROOT / 'dev45.jsonl')}
    base = keyed([r for r in read(OUT.parent / 'paired_full/records.jsonl') if r['condition'] == 'savp_static'])
    if len(samples) != 45 or base.keys() != samples.keys():
        raise ValueError('Invalid Dev45')
    POOL.mkdir(exist_ok=True, parents=True)
    records = []
    smoke = ['VStarBench_'+i for i in SMOKE]
    for key, row in base.items():
        raw = row['crop_plan']
        plan = CropPlan(**{**raw, 'image_size': tuple(raw['image_size']),
                           'selected': tuple(Proposal(**p) for p in raw['selected'])})
        views = {}
        if plan.box:
            with Image.open(Path(cfg.diag.image_root) / samples[key]['image']) as source:
                im = source.convert('RGB')
            views = build_views(im, plan, plan.slot(im).crop_img, cfg.savp)
        for name, (_, crop) in views.items():
            crop.save(POOL / f'{key}_{name}.png')
        t = row['first_spike']['prediction_step'] if views and row['first_spike'] else None
        prefix = tokenizer.decode(row['decoded_ids'][:t]) if t else ''
        label, reason = choose_view(views, prefix, row['question']) if t else (None, 'no_replay')
        records.append(dict(id=key, boxes={k: v[0] for k, v in views.items()}, committed=t,
                            prefix=prefix, selected=label, reason=reason))
    changed = [r['id'] for r in records if r['selected'] in ('context', 'detail')]
    for kind in ('detail', 'context'):
        if not any(r['id'] in smoke and r['selected'] == kind for r in records):
            extra = next((r['id'] for r in records if r['selected'] == kind), None)
            if extra:
                smoke.append(extra)
    for name, rows in [('audit', records), ('changed', [samples[k] for k in changed]),
                       ('smoke', [samples[k] for k in smoke])]:
        (POOL / f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(Counter(k for r in records for k in r['boxes']), Counter(r['reason'] for r in records))
    print('changed', changed, 'smoke', smoke)


if __name__ == '__main__':
    prepare()
