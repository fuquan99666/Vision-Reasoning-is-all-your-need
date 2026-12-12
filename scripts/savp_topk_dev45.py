"""Offline Dev45 audit. Run as python -m scripts.savp_topk_dev45."""
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from transformers import Qwen2VLImageProcessorFast

from scripts.savp_gate_dev45 import CONFIG, ROOT, keyed, read
from vreason.config import load_experiment_config
from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.pool import compute_iou
from vreason.savp.retrieval import Proposal, expand, pixels
from vreason.savp.static_pool import EvidenceCropPlanner

OUT = ROOT / "topk"


def inputs():
    samples = {}
    for name, count in [('pilot24', 24), ('dev_extra21', 21)]:
        rows = read(Path('results/savp_plan') / f'{name}.jsonl')
        if len(rows) != count:
            raise ValueError(name)
        samples.update({'VStarBench_' + str(r['question_id']): r for r in rows})
    if len(samples) != 45 or list(samples.values()) != read(ROOT / 'dev45.jsonl'):
        raise ValueError('Dev45 split mismatch')
    tables = [keyed(read(ROOT / path)) for path in
              ('full/candidates.jsonl', 'conservative/crop_plans.jsonl', 'decisions.jsonl')]
    if any(t.keys() != samples.keys() for t in tables):
        raise ValueError('Dev45 ID mismatch')
    return samples, *tables


def review(rows):
    for start in range(0, len(rows), 8):
        page = Image.new('RGB', (840, 8 * 146), 'white')
        draw = ImageDraw.Draw(page)
        for n, row in enumerate(rows[start:start+8]):
            y = n * 146
            draw.text((2, y), f"{row['id']} {row['question']}", fill='black')
            with Image.open(row['image']) as im:
                thumb = ImageOps.contain(im, (300, 126))
                page.paste(thumb, (0, y+18))
                for j, p in enumerate(row['top']):
                    x = 300 + j*180
                    box = pixels(p['box'], thumb.size)
                    draw.rectangle((box[0], y+18+box[1], box[2], y+18+box[3]),
                                   outline=['red', 'lime', 'cyan'][j])
                    crop = im.crop(pixels(expand(p['box'], .25), im.size))
                    page.paste(ImageOps.contain(crop, (178, 126)), (x, y+18))
        page.save(OUT / f'review{start//8}.jpg', quality=94)


def audit():
    samples, cache, plans, decisions = inputs()
    cfg = load_experiment_config(CONFIG)
    planner = EvidenceCropPlanner(cfg, Qwen2VLImageProcessorFast(patch_size=16, merge_size=2))
    parser = QuestionEvidenceParser()
    rows = []
    for key, sample in samples.items():
        spec = parser.parse(sample['question'])
        plan = plans[key]['static']
        dec = decisions[key]
        if cache[key]['key'] != plans[key]['key'] or plan['reason'] != dec['reasons']['conservative']:
            raise ValueError(key)
        path = Path(cfg.diag.image_root) / sample['image']
        proposals = [Proposal(**p) for p in cache[key]['candidates']]
        single = sample['category'] == 'direct_attributes' and len(spec.targets) == 1
        with Image.open(path) as im:
            rebuilt = json.loads(json.dumps(asdict(planner.build(im, spec, proposals))))
            for field in ('selected', 'box', 'reason', 'global_tokens', 'output_size', 'crop_tokens'):
                if rebuilt[field] != plan[field]:
                    raise ValueError((key, field, rebuilt[field], plan[field]))
            groups = []
            for i, target in enumerate(spec.targets):
                ranked = sorted((p for p in proposals if p.target == i), key=lambda p: (-p.rank, p.box))
                selected = next((p for p in plan['selected'] if p['target'] == i), None)
                a = selected if plan['box'] else None
                top = []
                for p in ranked:
                    overlap = compute_iou(p.box, a['box']) if a else None
                    item = dict(asdict(p), iou_a=overlap, is_a=asdict(p) == a,
                                gap_a=a['rank']-p.rank if a else None)
                    if single:
                        trial = planner.build(im, spec, [p])
                        item.update(reason=trial.reason, crop=trial.box, tokens=trial.crop_tokens)
                    top.append(item)
                groups.append(dict(target=target.entity, candidates=top))
        row = dict(id=int(sample['question_id']), question=sample['question'].splitlines()[0],
                   image=str(path), groups=groups, single=single, e2=dec['scores']['conservative'],
                   reason=plan['reason'], crop=plan['box'])
        if single:
            candidates = groups[0]['candidates']
            b = next((j for j,p in enumerate(candidates) if plan['box'] and not p['is_a']
                      and p['iou_a'] < cfg.savp.iou_dedup_threshold), None)
            row.update(top=candidates[:3], b=b, valid=sum(p['reason']=='accepted' for p in candidates))
        rows.append(row)
    return sorted(rows, key=lambda r: r['id'])


def report(rows):
    path = Path('docs/savp_handoff/topk_review.tsv')
    with path.open() as f:
        labels = {int(x['id']): x for x in csv.DictReader(f, delimiter='\t')}
    table = ['| ID | 目标 | 有效候选数 | A/B 分差 | A 命中 | B 命中 | 第三名命中 | B 拒绝原因 | E2 |',
             '|---|---|---|---|---|---|---|---|---|']
    pairs = []
    passed = mounted = 0
    for r in rows:
        target = ' / '.join(g['target'] for g in r['groups'])
        gap = a_hit = b_hit = third = valid = '—'
        reason = '关系题'
        if r['single']:
            label = labels.pop(r['id'])
            top = r['top']
            digest = hashlib.sha256(json.dumps([p['box'] for p in top]).encode()).hexdigest()
            hits = label['hits'].strip('-')
            if digest != label['boxes_sha256'] or len(hits) != len(top):
                raise ValueError(f"Review changed boxes for {r['id']}")
            valid = r['valid']
            third = hits[2] if len(top) == 3 else '—'
            reason = '无 A / ' + r['reason']
            if r['crop']:
                mounted += 1
                a_hit = hits[next(i for i,p in enumerate(top) if p['is_a'])]
                reason = '无备选'
            if r['b'] is not None:
                j = r['b']
                b = top[j]
                gap = f"{b['gap_a']:.3f}"
                b_hit = hits[j]
                reason = b['reason']
                if reason == 'accepted':
                    passed += 1
                    if str(j+1) in label['same_as_a']:
                        reason = '同实例'
                    else:
                        reason = '—'
                        pairs.append(a_hit + b_hit)
        score = '对' if r['e2'] else '错'
        table.append(f"| {r['id']} | {target} | {valid} | {gap} | {a_hit} | {b_hit} | {third} | {reason} | {score} |")
    if labels:
        raise ValueError('Unused reviews')
    single = sum(r['single'] for r in rows)
    summary = (f"单目标属性题 {single}/{len(rows)}，有 A {mounted}/{single}，备选独立通过 {passed}/{mounted}，"
               f"排除目视同实例后可用 B {len(pairs)}/{mounted}。其中 A 错 B 对 {pairs.count('NY')}，"
               f"A 对 B 错 {pairs.count('YN')}，无法判断 {sum('?' in p for p in pairs)}，"
               f"分母均为 {len(pairs)}。")
    return '\n'.join([summary, '', *table, ''])


if __name__ == '__main__':
    rows = audit()
    OUT.mkdir(exist_ok=True)
    review([r for r in rows if r['single']])
    (OUT / 'audit.json').write_text(json.dumps(rows, indent=2))
    (OUT / 'table.md').write_text(report(rows))
