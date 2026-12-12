"""One bounded second search. No access to the sample ID, answer or future text."""
from dataclasses import asdict, replace
from itertools import product
import time

from .pool import compute_iou
from .retrieval import Proposal, expand, pixels, remap, _nms, _refined_rank

RECOVER = frozenset({'weak_evidence', 'missing_target', 'low_density', 'low_relation_gain'})


def search_windows(expert, image, plan, req):
    tiles = expert.tile_boxes(*image.size)[1:]
    prompts = [req.query] + ([req.context] if req.context else [])
    scores = expert.similarities([image.crop(box) for box in tiles], prompts)
    windows = []
    def add(box, source):
        if len(windows) < 3 and all(compute_iou(box, b) < .5 for b, _ in windows):
            windows.append((box, source))
    if plan.box:
        x, y, u, v = plan.box
        norm = x/image.width, y/image.height, u/image.width, v/image.height
        add(pixels(expand(norm, .5), image.size), 'local')
    if req.context:
        add(tiles[int(scores[:, 1].argmax())], 'context')
    for i in sorted(range(len(tiles)), key=lambda j: -scores[j, 0]):
        add(tiles[i], 'global')
    return windows


def rerank(expert, image, rows, spec, req):
    if not rows:
        return []
    crops = [image.crop(pixels(expand(p.box, pad), image.size)) for p in rows for pad in (0., .5)]
    queries = [q for t in spec.targets for q in (t.entity, t.semantic_query+' '+req.query)]
    sims = expert.similarities(crops, queries)
    result = []
    for j, row in enumerate(rows):
        a = float(sims[2*j, 2*row.target])
        b = float(sims[2*j+1, 2*row.target+1])
        p = replace(row, core_similarity=a, context_similarity=b, semantic=(a+b)/2, context=None)
        result.append(replace(p, rank=_refined_rank(p, None)))
    return result


def reground(expert, planner, image, spec, initial, candidates, req):
    start = time.perf_counter()
    windows = search_windows(expert, image, initial, req)
    groups = [[] for _ in spec.targets]
    trace = dict(request=asdict(req), query=req.query, windows=windows, calls=0)
    for box, source in windows:
        tile = image.crop(box)
        # Detect each role independently to avoid fused multi-object labels.
        for i, target in enumerate(spec.targets):
            trace['calls'] += 1
            for c in expert._detect(tile, [target.detector_queries[-1]]):
                b = remap(c.bbox, box, image.size)
                if min((b[2]-b[0])*image.width, (b[3]-b[1])*image.height) < 8:
                    continue
                p = Proposal(i, b, target.entity, 'gdino_local', c.score,
                             refined_local=spec.evidence_type == 'attribute')
                if p.eligible(expert.cfg):
                    groups[i].append(p)
    fresh = [p for g in groups for p in _nms(g, expert.cfg.iou_dedup_threshold)]
    old = list(initial.selected)
    if not old:
        # A missing role can coexist with a valid cached partner.
        for i in range(len(spec.targets)):
            role = [p for p in candidates if p.target == i and p.eligible(expert.cfg)]
            if role:
                old.append(max(role, key=lambda p: p.rank))
    ranked = rerank(expert, image, old + fresh, spec, req)
    prior, new = ranked[:len(old)], ranked[len(old):]
    trace.update(old=[asdict(p) for p in prior], candidates=[asdict(p) for p in new], trials=[])
    def finish(plan, reason):
        trace.update(reason=reason, search_ms=round((time.perf_counter()-start)*1000, 3))
        return plan, trace
    if not new:
        return finish(None, 'no_new_candidate')
    choices = [[p for p in ranked if p.target == i] for i in range(len(spec.targets))]
    if not all(choices):
        return finish(None, 'missing_role')
    trials = sorted(product(*choices), key=lambda ps: -sum(p.rank for p in ps))
    for trial in trials:
        if not any(p in new for p in trial):
            continue
        overlap = [max((compute_iou(p.box, o.box) for o in prior if o.target == p.target), default=0.)
                   for p in trial]
        attempt = dict(boxes=[p.box for p in trial], iou=overlap, rank=sum(p.rank for p in trial))
        trace['trials'].append(attempt)
        if initial.box and min(overlap) >= .8:
            attempt['reason'] = 'duplicate'
            continue
        # A stronger second role cannot compensate for losing the first one.
        # A rejected crop may still have a reliable individual role.
        if any(p.rank < o.rank for p in trial for o in prior if p.target == o.target):
            attempt['reason'] = 'weaker_role'
            continue
        if initial.box and attempt['rank'] <= sum(p.rank for p in prior):
            attempt['reason'] = 'lower_rank'
            continue
        proposal = planner.build(image, spec, list(trial))
        attempt['reason'] = proposal.reason
        if not proposal.box:
            continue
        if initial.box and compute_iou(proposal.box, initial.box) >= .8:
            attempt['reason'] = 'duplicate_crop'
            continue
        trace.update(selected=asdict(proposal), iou=overlap)
        return finish(proposal, 'accepted')
    return finish(None, 'no_admissible_change')
