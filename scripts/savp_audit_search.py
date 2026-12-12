"""Paired Dev45 audit. Never fill a missing eligible run with a fallback."""
import argparse
from hashlib import sha256
import math
from pathlib import Path

from PIL import Image, ImageOps
from tokenizers import Tokenizer

from scripts.savp_gate_dev45 import read, keyed
from scripts.savp_splits import DATA, OUT, splits
from vreason.diagnostics.integrity import audit_results
from vreason.savp.config import COMPRESSED, REGROUND, SEMANTIC
from vreason.savp.evidence_query import clauses, IDENTITY
from vreason.savp.views import compressed_global

RUNS = {
    'control_smoke': ('smoke4', 'rebuild c256 c512'),
    'missing': ('missing', 'rebuild_all'),
    'control': ('same', 'rebuild c256 c512'),
    'query_smoke': ('smoke4', 'r2'),
    'dynamic_smoke': ('smoke', 's2 r1 r2 late'),
    'combo_smoke': ('smoke4', 'adaptive'),
    'combo': ('search', 'adaptive'),
    'semantic': ('same', 's1 s2'),
    'ground': ('search', 'search r1 r2 demand'),
    'late': ('late', 'late'),
}


def read_base():
    records = audit_results(DATA/'paired_full')[0]
    return keyed([r for r in records if r['condition']=='savp_static'])


def cue_step(base, tok):
    ids = base['decoded_ids'][:base['think_end_step']]
    return next((n for n in range(1,len(ids)+1)
                 if IDENTITY.search(clauses(tok.decode(ids[:n])))), None)


def check(base, row, sample, tok, smoke):
    key, mode = row['id'], row['condition']
    def require(ok, why):
        if not ok:
            raise ValueError(f'{key} {mode} {why}')
    plan = base['crop_plan']
    require(all(row[k]==base[k] for k in ('question','gold','crop_rgb_sha256','visual_token_counts',
                                           'input_tokens','model','retrieval_key')), 'initial input')
    require(not any(row[k] for k in ('early_stopped','context_resets','apcd_applied_steps','mrope_reanchors')),
            'other intervention')
    decision = row['decision']
    t = (base['first_spike'] or {}).get('prediction_step')
    if mode == 'replay_late' and plan['box']:
        t = cue_step(base,tok)
    else:
        require(row['first_spike']==base['first_spike'], 'entropy changed')
    if t:
        require(row['decoded_ids'][:t] == base['decoded_ids'][:t], 'prefix changed')
    if mode in REGROUND:
        require(decision.get('committed') == t, 'request step')
        if t:
            require(decision['calls'] <= 3*len(plan['selected'] or [1,2]), 'search budget')
            if mode == 'replay_r2':
                require(decision['branch']['tokens'] <= 48, 'query budget')
    events = row['injection_events']
    rebuild = (mode == 'replay_rebuild_all' or (mode == 'replay_rebuild' and plan['box'])) and t
    new = decision.get('reason') == 'accepted'
    expected = bool(t and (plan['box'] or new) and not rebuild)
    require(len(events)==row['n_injections']==row['triggers_fired']==int(expected), 'event count')
    if not expected:
        require(not row['replay_visual_tokens'] and not row['replay_delimiter_tokens'], 'empty budget')
        if rebuild:
            require(decision['action']=='rebuild' and decision['committed']==t, 'missing rebuild')
        else:
            require(row['decoded_ids']==base['decoded_ids'] and row['score']==base['score'], 'fallback')
            return
    else:
        event = events[0]
        require(event['committed_tokens']==t and event['step']==row['replay']['inserted_step']==t-1,
                'injection step')
        require(event['recomputed'] and event['deepstack_layers']>0 and event['rope_end']>event['rope_start'],
                'visual features')
        images = []
        with Image.open(Path('data/vstar')/sample['image']) as f:
            im = f.convert('RGB')
        label = 'A'
        compressed = mode in COMPRESSED or (mode == 'replay_adaptive' and 'branch' in decision)
        if compressed:
            images.append(compressed_global(im, COMPRESSED.get(mode,512), 32))
        if new:
            label = 'new'
            plan = decision['selected']
            require(plan['reason']=='accepted' and plan['box']==event['view_box'], 'gate')
        if mode in SEMANTIC or 'scores' in decision:
            label = decision['selected']
            require(label==max(decision['scores'], key=lambda k:(decision['scores'][k],k=='A')), 'ranking')
            plan = dict(plan,box=event['view_box'])
        images.append(ImageOps.pad(im.crop(plan['box']),tuple(plan['output_size']),
                                   method=Image.Resampling.BICUBIC, color=(123,117,104)))
        require(event['views']==(['small'] if compressed else [])+[label], 'view order')
        require([sha256(i.tobytes()).hexdigest() for i in images]==event['rgb'], 'RGB')
        counts = [math.prod(g)//4 for g in event['grid']]
        require(counts[-1]==plan['crop_tokens'] and len(counts)==len(images), 'grid')
        if compressed:
            require(counts[0]==math.prod(images[0].size)//1024 <= COMPRESSED.get(mode,512), 'small resolution')
        start = base['input_tokens']+t
        spans, end = [], start
        for n in counts:
            spans.append([end+1,end+n+1])
            end += n+2
        require(event['image_spans']==spans and event['kv_start']==start and event['kv_end']==end
                and event['chunk_len']==end-start and row['replay_visual_tokens']==sum(counts)
                and row['replay_delimiter_tokens']==2*len(images), 'span')
    if smoke or mode == 'replay_rebuild_all':
        v = (events[0] if events else decision)['verification']
        require(v['same_argmax'] and v['total_variation']<=.01, 'native verification')


def audit(name, base=None):
    base = base or read_base()
    group, modes = RUNS[name]
    groups, samples = splits()
    keys = groups[group] if group!='smoke4' else list(keyed(read(DATA/'preflight/smoke4.jsonl')))
    rows = audit_results(OUT/name)[0]
    expected = {(k,'replay_'+m) for m in modes.split() for k in keys}
    if {(r['id'],r['condition']) for r in rows} != expected:
        raise ValueError('Split mismatch')
    tok = Tokenizer.from_file('models/Qwen3-VL-8B-Thinking/tokenizer.json')
    for row in rows:
        check(base[row['id']], row, samples[row['id']], tok, 'smoke' in name)
    print(name, len(rows), 'verified')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=RUNS)
    for name in parser.parse_args().names:
        audit(name)
