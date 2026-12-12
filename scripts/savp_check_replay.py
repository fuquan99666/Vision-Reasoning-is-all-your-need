"""Validate paired E2/E3/E4 or E2/E5 runs against Dev45 references before summarizing."""
import argparse
import json
from pathlib import Path
from functools import lru_cache

from scripts.savp_gate_dev45 import keyed, read
from scripts.savp_prepare_replay import OUT
from vreason.diagnostics.integrity import audit_results
from vreason.savp.config import VIEW_CONDITIONS
from vreason.savp.replay import FIXED_TOKENS, LOOK_AGAIN


@lru_cache(maxsize=1)
def reflection_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file('models/Qwen3-VL-8B-Thinking/tokenizer.json')


def reflection_step(a):
    """Independently check the first matching prefix, including its token boundary."""
    tokenizer = reflection_tokenizer()
    ids = a['decoded_ids'][:a['think_end_step']]
    return next((i for i in range(len(ids)) if LOOK_AGAIN.search(tokenizer.decode(ids[:i+1]))), None)


def check_pair(sample, ref, a, b, smoke):
    def require(ok, message):
        if not ok:
            raise ValueError(f"{sample['id']}: {message}")

    crop = sample['crop']
    for r in (a, b):
        require(r['question'] == sample['question'] and r['crop_plan']['reason'] == sample['gate']
                and r['visual_token_counts'] == ref['visual_token_counts']
                and r['crop_rgb_sha256'] == (crop and crop['rgb_sha256'])
                and r['crop_plan']['box'] == (crop and crop['box'])
                and r['crop_plan']['output_size'] == (crop and crop['size']), 'input changed')
        require(not any(r[k] for k in ('early_stopped', 'saliency_calls', 'context_resets',
                                       'apcd_applied_steps', 'mrope_reanchors'))
                and r['sink_mode'] == r['reanchor_mode'] == 'none', 'unexpected intervention')
    require(not a['injection_events'] and all(a[k] == ref[k] for k in
            ('output', 'score', 'pred', 'think_end_step', 'generated_tokens')), 'E2 mismatch')
    require(a['input_tokens'] == b['input_tokens'], 'input length mismatch')
    mode = b['condition']
    if mode == 'replay_reflection':
        signal = reflection_step(a)
    elif mode == 'replay_entropy' or mode in VIEW_CONDITIONS:
        spike = a['first_spike']
        require(spike == b['first_spike'], 'entropy signal mismatch')
        if spike:
            require(spike['z'] > 2 and FIXED_TOKENS <= spike['prediction_step'] <= ref['think_end_step'],
                    'invalid entropy signal')
        signal = spike['prediction_step'] - 1 if spike else None
    else:
        signal = FIXED_TOKENS - 1 if ref['think_end_step'] >= FIXED_TOKENS else None
    expected = signal is not None and bool(crop)
    if mode != 'replay_reflection':
        require(a['prefix_token_ids'] == b['prefix_token_ids']
                and len(a['prefix_token_ids']) == min(FIXED_TOKENS, a['generated_tokens']), 'prefix mismatch')
    if mode == 'replay_fixed':
        require(expected == ref['expected_e3'], 'reference mismatch')
    state = b['replay']
    events = b['injection_events']
    require(len(events) == b['n_injections'] == b['triggers_fired'] == int(expected), 'event count')
    counts = []
    if expected:
        if mode in ('replay_global', 'replay_joint', 'replay_joint_pool'):
            counts.append(a['visual_token_counts'][0])
        if mode != 'replay_global':
            counts.append(crop['tokens'])
    require(b['replay_visual_tokens'] == sum(counts)
            and b['replay_delimiter_tokens'] == 2 * len(counts), 'budget mismatch')
    step = signal
    require(state['signal_step'] == signal
            and state['request_step'] == state['inserted_step'] == (step if expected else None),
            'event timing')
    if not expected:
        if 'decoded_ids' in a:
            require(a['decoded_ids'] == b['decoded_ids'], 'fallback tokens changed')
        require(state['skip_reason'] == ('think_ended' if signal is None else 'no_crop')
                and all(a[k] == b[k] for k in ('output', 'score', 'pred', 'generated_tokens', 'think_end_step')),
                'fallback changed')
        return
    committed = step + 1
    if mode != 'replay_fixed' or 'decoded_ids' in a:
        require(len(b['decoded_ids']) >= committed and
                a['decoded_ids'][:committed] == b['decoded_ids'][:committed], 'dynamic prefix mismatch')
    event, start = events[0], a['input_tokens'] + committed
    spans = []
    end = start
    for count in counts:
        spans.append([end+1, end+count+1])
        end += count+2
    trigger = 'entropy' if mode in VIEW_CONDITIONS else mode.removeprefix('replay_')
    require(event['trigger'] == trigger and event['mode'] == mode
            and event['step'] == step and not state['skip_reason']
            and event['committed_tokens'] == committed and event['kv_start'] == start
            and event['kv_end'] == end and event['chunk_len'] == end-start
            and event['image_tokens'] == sum(counts)
            and event.get('image_spans', [event['image_span']]) == spans
            and event['deepstack_layers'] > 0 and event['rope_end'] > event['rope_start'], 'invalid chunk')
    if mode in VIEW_CONDITIONS:
        from hashlib import sha256
        from PIL import Image, ImageOps
        import math

        with Image.open(Path('data/vstar') / sample['image']) as image:
            im = image.convert('RGB')
        views, hashes = [], []
        if mode != 'replay_local_pool':
            views.append('G')
            hashes.append(sha256(im.tobytes()).hexdigest())
        if mode != 'replay_global':
            label = event['views'][-1]
            require(label in (('A', 'context', 'detail') if mode.endswith('_pool') else ('A',)), 'view')
            views.append(label)
            if label == 'A':
                hashes.append(crop['rgb_sha256'])
            else:
                view = ImageOps.pad(im.crop(event['view_box']), tuple(crop['size']),
                                    method=Image.Resampling.BICUBIC, color=(123, 117, 104))
                hashes.append(sha256(view.tobytes()).hexdigest())
                require(hashes[-1] != crop['rgb_sha256'], 'unchanged alternative')
        require(event['recomputed'] and event['views'] == views and event['rgb'] == hashes
                and [math.prod(g)//4 for g in event['grid']] == counts, 'incorrect replay images')
    if smoke:
        check = event['verification']
        require(check['same_argmax'] and check['total_variation'] <= 0.01, f"full recompute {check}")


def summarize(rows, manifest, refs, smoke, mode='replay_fixed'):
    arms = {name: keyed([r for r in rows if r['condition'] == name])
            for name in ('savp_static', mode)}
    if len(rows) != 2 * len(manifest) or any(x.keys() != manifest.keys() for x in arms.values()):
        raise ValueError('Expected exactly the paired baseline and replay IDs')
    rescued, harmed = [], []
    for key, sample in manifest.items():
        a, b = arms['savp_static'][key], arms[mode][key]
        check_pair(sample, refs[key], a, b, smoke)
        if b['score'] != a['score']:
            (rescued if b['score'] else harmed).append(key)
    dynamic = list(arms[mode].values())
    total = sum(r['score'] for r in dynamic)
    if total != sum(r['score'] for r in arms['savp_static'].values()) + len(rescued) - len(harmed):
        raise ValueError('Score accounting mismatch')
    return dict(samples=len(dynamic), correct=total,
                changed_outputs=[r['id'] for r in dynamic if r['output'] != arms['savp_static'][r['id']]['output']],
                changed_answers=[r['id'] for r in dynamic if r['pred'] != arms['savp_static'][r['id']]['pred']], rescued=rescued, harmed=harmed,
                eligible=sum(bool(s['crop']) for s in manifest.values()),
                inserted=sum(r['n_injections'] for r in dynamic),
                visual_tokens=sum(r['replay_visual_tokens'] for r in dynamic),
                delimiter_tokens=sum(r['replay_delimiter_tokens'] for r in dynamic),
                generated_tokens=sum(r['generated_tokens'] for r in dynamic),
                truncated=sum(r['truncated'] for r in dynamic), unparsed=sum(r['unparsed'] for r in dynamic))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke4', action='store_true')
    strategies = parser.add_mutually_exclusive_group()
    strategies.add_argument('--reflection', action='store_true', help='Check E2/E5 with full cache rebuild')
    strategies.add_argument('--both', action='store_true', help='Check E2/E3/E4 with full cache rebuild')
    args = parser.parse_args()
    manifest = keyed(read(OUT / ('smoke4.jsonl' if args.smoke4 else 'dev45.jsonl')))
    refs = keyed(read(OUT / 'e2_reference.jsonl'))
    rows = audit_results(args.folder)[0]
    modes = ['replay_reflection' if args.reflection else 'replay_fixed']
    if args.both:
        modes.append('replay_entropy')
    if args.both or args.reflection:
        if any(not e['recomputed'] for r in rows for e in r['injection_events']):
            raise ValueError('Expected full recomputation')
    if len(rows) != (1 + len(modes)) * len(manifest):
        raise ValueError('Unexpected row count')
    results = {}
    for mode in modes:
        pair = [r for r in rows if r['condition'] in ('savp_static', mode)]
        result = summarize(pair, manifest, refs, args.smoke4, mode)
        if args.smoke4 and (result['truncated'] or result['unparsed']):
            raise ValueError('Incomplete smoke outputs')
        results[mode] = result
    if args.both:
        from scripts.savp_replay_review import review
        results["comparison"] = review(args.folder, rows)
    if not (args.both or args.reflection):
        results = results['replay_fixed']
        results['e3_correct'] = results.pop('correct')
    print(json.dumps(results, indent=2))
