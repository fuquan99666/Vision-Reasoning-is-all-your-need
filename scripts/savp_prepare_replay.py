"""Build CPU-only E3 inputs and separate E2 references, never dynamic results."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from PIL import Image

from scripts.savp_gate_dev45 import CONFIG, load_generations, reconstruct
from scripts.savp_topk_dev45 import inputs
from vreason.config import load_experiment_config
from vreason.savp.replay import FIXED_TOKENS

OUT = Path('results/savp_replay/dev45/preflight')
SMOKE = ('3', '0', '18', '25')


def prepare():
    samples, _, gated, decisions = inputs()
    base, full = load_generations()
    plans = reconstruct(samples, base, full)
    cfg = load_experiment_config(CONFIG)
    manifest, refs = {}, {}
    for key, sample in samples.items():
        gate = gated[key]['static']
        plan = replace(plans[key], image_size=tuple(plans[key].image_size))
        record = full[key] if gate['box'] else base[key]
        decision = decisions[key]
        if (gate['reason'] != decision['reasons']['conservative']
                or record['score'] != decision['scores']['conservative']
                or record['truncated'] or record['unparsed'] or not record['has_think_end']):
            raise ValueError(f'Invalid E2 reference {key}')
        crop = None
        if gate['box']:
            with Image.open(Path(cfg.diag.image_root) / sample['image']) as image:
                slot = plan.slot(image)
                # Mirror CropPlan.slot's cache key without writing missing entries.
                source = image.crop(plan.box).convert('RGB')
                key_hash = hashlib.sha256(str((1, source.size, tuple(plan.output_size))).encode())
                key_hash.update(source.tobytes())
                path = Path(cfg.savp.retrieval_dir) / 'crops' / (key_hash.hexdigest() + '.png')
            pixels = slot.crop_img
            with Image.open(path) as cached:
                if cached.size != pixels.size or cached.convert('RGB').tobytes() != pixels.tobytes():
                    raise ValueError(f'Cached pixels changed for {key}')
            if (list(plan.box) != gate['box'] or list(pixels.size) != gate['output_size']
                    or plan.crop_tokens != gate['crop_tokens']):
                raise ValueError(f'E2 crop mismatch {key}')
            crop = dict(box=gate['box'], size=pixels.size, tokens=plan.crop_tokens,
                        rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
        manifest[key] = dict(id=key, question=sample['question'], image=sample['image'],
                             gate=gate['reason'], crop=crop)
        # think_end_step is the zero-based index of the closing marker.
        expected = bool(crop and record['think_end_step'] >= FIXED_TOKENS)
        refs[key] = dict(id=key, expected_e3=expected, **{k: record[k] for k in (
            'output', 'pred', 'score', 'think_end_step', 'generated_tokens', 'visual_token_counts')})
    if (sum(bool(r['crop']) for r in manifest.values()) != 29
            or sum(r['score'] for r in refs.values()) != 41
            or sum(r['generated_tokens'] for r in refs.values()) != 4558):
        raise ValueError('Unexpected E2 baseline')
    return manifest, refs


def main():
    manifest, refs = prepare()
    smoke = [manifest['VStarBench_' + i] for i in SMOKE]
    OUT.mkdir(parents=True, exist_ok=True)
    samples, *_ = inputs()
    smoke_samples = [samples[r['id']] for r in smoke]
    for name, rows in [('smoke4_questions', smoke_samples), ('dev45', manifest.values()), ('smoke4', smoke), ('e2_reference', refs.values())]:
        (OUT / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    expected = [k for k, r in refs.items() if r['expected_e3']]
    print('E2 projected E3 count, visual tokens, delimiters:', len(expected),
          sum(manifest[k]['crop']['tokens'] for k in expected), 2 * len(expected))
    for r in smoke:
        ref = refs[r['id']]
        print(r['id'], r['gate'], ref['think_end_step'], ref['expected_e3'])


if __name__ == '__main__':
    main()
