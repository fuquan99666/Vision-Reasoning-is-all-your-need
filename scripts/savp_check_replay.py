"""Validate paired E2/E3 runs against Dev45 references before summarizing."""
import argparse
import json
from pathlib import Path

from scripts.savp_gate_dev45 import keyed, read
from scripts.savp_prepare_replay import OUT
from vreason.diagnostics.integrity import audit_results
from vreason.savp.replay import FIXED_TOKENS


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
    require(a['input_tokens'] == b['input_tokens'] and a['prefix_token_ids'] == b['prefix_token_ids']
            and len(a['prefix_token_ids']) == min(FIXED_TOKENS, a['generated_tokens']), 'prefix mismatch')
    expected = ref['expected_e3']
    state = b['replay']
    events = b['injection_events']
    require(len(events) == b['n_injections'] == b['triggers_fired'] == int(expected), 'event count')
    require(b['replay_visual_tokens'] == (crop['tokens'] if expected else 0)
            and b['replay_delimiter_tokens'] == 2 * int(expected), 'budget mismatch')
    step = FIXED_TOKENS - 1
    require(state['signal_step'] == (step if ref['think_end_step'] >= FIXED_TOKENS else None)
            and state['request_step'] == state['inserted_step'] == (step if expected else None),
            'event timing')
    if not expected:
        require(state['skip_reason'] == ('think_ended' if ref['think_end_step'] < FIXED_TOKENS else 'no_crop')
                and all(a[k] == b[k] for k in ('output', 'score', 'pred', 'generated_tokens', 'think_end_step')),
                'fallback changed')
        return
    event, start, count = events[0], a['input_tokens'] + FIXED_TOKENS, crop['tokens']
    require(event['mode'] == 'replay_fixed' and event['step'] == step and not state['skip_reason']
            and event['committed_tokens'] == FIXED_TOKENS and event['kv_start'] == start
            and event['kv_end'] == start + count + 2 and event['chunk_len'] == count + 2
            and event['image_tokens'] == count and event['image_span'] == [start+1, start+1+count]
            and event['deepstack_layers'] > 0 and event['rope_end'] > event['rope_start'], 'invalid chunk')
    if smoke:
        check = event['verification']
        require(check['same_argmax'] and check['total_variation'] <= 0.01, f"full recompute {check}")


def summarize(rows, manifest, refs, smoke):
    arms = {name: keyed([r for r in rows if r['condition'] == name])
            for name in ('savp_static', 'replay_fixed')}
    if len(rows) != 2 * len(manifest) or any(x.keys() != manifest.keys() for x in arms.values()):
        raise ValueError('Expected exactly the paired E2 and E3 IDs')
    rescued, harmed = [], []
    for key, sample in manifest.items():
        a, b = arms['savp_static'][key], arms['replay_fixed'][key]
        check_pair(sample, refs[key], a, b, smoke)
        if b['score'] != a['score']:
            (rescued if b['score'] else harmed).append(key)
    dynamic = list(arms['replay_fixed'].values())
    total = sum(r['score'] for r in dynamic)
    if total != sum(r['score'] for r in arms['savp_static'].values()) + len(rescued) - len(harmed):
        raise ValueError('Score accounting mismatch')
    return dict(samples=len(dynamic), e3_correct=total, rescued=rescued, harmed=harmed,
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
    args = parser.parse_args()
    manifest = keyed(read(OUT / ('smoke4.jsonl' if args.smoke4 else 'dev45.jsonl')))
    refs = keyed(read(OUT / 'e2_reference.jsonl'))
    result = summarize(audit_results(args.folder)[0], manifest, refs, args.smoke4)
    print(json.dumps(result, indent=2))
    if args.smoke4 and (result['truncated'] or result['unparsed']):
        raise ValueError('Incomplete smoke outputs')
