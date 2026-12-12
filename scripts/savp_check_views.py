"""Audit new replay arms against the exact existing E2/E4 Dev45 run."""
import argparse
import json
from pathlib import Path

from scripts.savp_check_replay import OUT, audit_results, keyed, read, summarize, VIEW_CONDITIONS


def check(folder, smoke=False):
    manifest = keyed(read(OUT / ('smoke4.jsonl' if smoke else 'dev45.jsonl')))
    refs = keyed(read(OUT / 'e2_reference.jsonl'))
    baseline = audit_results(OUT.parent / 'paired_full')[0]
    base = [r for r in baseline if r['id'] in manifest and r['condition'] == 'savp_static']
    e4 = keyed([r for r in baseline if r['condition'] == 'replay_entropy'])
    rows = audit_results(folder)[0]
    modes = sorted({r['condition'] for r in rows})
    if not modes or not set(modes) <= VIEW_CONDITIONS:
        raise ValueError('Expected only view experiments')
    plans = keyed(read(OUT.parent / 'pool/audit.jsonl')) if any(m.endswith('_pool') for m in modes) else {}
    results = {}
    for mode in modes:
        arm = [r for r in rows if r['condition'] == mode]
        result = summarize(base + arm, manifest, refs, smoke, mode)
        for r in arm:
            ref = e4[r['id']]
            if mode.endswith('_pool'):
                plan = plans[r['id']]
                event = r['injection_events'][0] if r['n_injections'] else None
                if (not event and plan['selected']) or (event and (
                        event['views'][-1] != plan['selected'] or event['reason'] != plan['reason']
                        or event['view_box'] != plan['boxes'][plan['selected']]
                        or event['committed_tokens'] != plan['committed']
                        or event['available'] != list(plan['boxes']))):
                    raise ValueError(f"Pool decision differs from preflight: {r['id']}")
            if r['replay']['inserted_step'] != ref['replay']['inserted_step']:
                raise ValueError('Replay timing changed')
        if smoke and (result['unparsed'] or result['truncated']):
            raise ValueError(f'Incomplete smoke outputs: {mode}')
        result['vs_e4'] = [r['id'] for r in arm if r['pred'] != e4[r['id']]['pred']]
        result['selected'] = {r['id']: r['injection_events'][0]['views'] for r in arm if r['n_injections']}
        results[mode] = result
    (folder / 'summary.json').write_text(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke4', action='store_true')
    args = parser.parse_args()
    for name, summary in check(args.folder, args.smoke4).items():
        print(name, {k: v for k, v in summary.items() if k not in ('selected', 'changed_outputs')})
