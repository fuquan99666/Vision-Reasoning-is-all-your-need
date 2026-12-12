"""Freeze matched Dev45 opportunities from E2. Never select using scores or suffixes."""
import json
from pathlib import Path

from scripts.savp_gate_dev45 import ROOT, keyed, read
from vreason.savp.reground import RECOVER

DATA = Path('results/savp_replay/dev45')
OUT = DATA / 'explore'


def splits():
    samples = {'VStarBench_'+str(r['question_id']): r for r in read(ROOT / 'dev45.jsonl')}
    static = keyed([r for r in read(DATA / 'paired_full/records.jsonl') if r['condition']=='savp_static'])
    if len(samples) != 45 or static.keys() != samples.keys():
        raise ValueError('Expected Dev45')
    groups = {'same': [], 'search': [], 'late': [], 'smoke': [], 'all': list(samples)}
    for k, r in static.items():
        plan = r['crop_plan']
        if plan['box'] or plan['reason'] in RECOVER:
            groups['late'].append(k)
            if r['first_spike']:
                groups['search'].append(k)
                if plan['box']:
                    groups['same'].append(k)
        if k.split('_')[-1] in ('0','3','18','25','159','184','81'):
            groups['smoke'].append(k)
    groups['missing'] = [k for k in groups['search'] if k not in groups['same']]
    return groups, samples


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    groups, samples = splits()
    for name, keys in groups.items():
        print(name, len(keys))
        (OUT / f'{name}.jsonl').write_text(''.join(json.dumps(samples[k])+'\n' for k in keys))
