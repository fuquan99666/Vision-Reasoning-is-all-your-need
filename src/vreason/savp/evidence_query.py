"""Neutral, prefix-only grounding requests. The detector target always comes from the question."""
from dataclasses import dataclass, replace
import json
import re

from .evidence import clean_question, _COLORS

IDENTITY = re.compile(r"\b(?:which one|where is|where's|part of|do (?:i|we|you) see|"
                      r"(?:can(?:not|'t)|don't) (?:find|locate|see|tell)|is (?:it|that|this) (?:a|the)|"
                      r"not sure|looks like|might be|check (?:the |this )?(?:second )?image again)\b", re.I)
_DETAIL = re.compile(r"\b(?:texture|surface|material|colou?r|pattern|blurry|shape|details?)\b", re.I)
_BAD = re.compile(rf"\b(?:{_COLORS}|golden|metal\w*|plastic|wood\w*|steel|left|right|above|below|"
                  r"answer|options?|choices?|none|null|image|picture|background|something|object|unknown)\b", re.I)
_RELATIONS = ('near', 'on', 'behind', 'inside', 'with', 'held by', 'worn by', 'part of', 'next to')
_CONTEXT = re.compile(r"\b(part of|next to|near|behind|inside|on|with) (?:the |a |an )?([a-z]+)\b", re.I)
_OWNER = re.compile(r"\b(person|man|woman|child|boy|girl|kid|people) (wearing|holding|carrying|walking with)\b", re.I)


@dataclass(frozen=True)
class Request:
    target: str
    context: str = ''
    relation: str = ''
    need: str = 'identify'

    @property
    def query(self):
        phrase = f"{self.target} {self.relation} {self.context}" if self.context else self.target
        return f"{phrase} surface details" if self.need == 'detail' else phrase


def _safe_context(value, question, target):
    options = set(re.findall(r"\b[a-z]+\b", ' '.join(re.split(r"\([A-J]\)", question)[1:]).lower()))
    words = set(value.split())
    return bool(re.fullmatch(r"[a-z]{3,}(?: [a-z]{3,}){0,2}", value)
                and not _BAD.search(value) and not words.intersection(options | set(target.split())))


def clauses(prefix):
    parts = [p.strip() for p in re.split(r"[.!?;\n]+", prefix.lower()) if p.strip()]
    return " ".join(re.split(r"\b(?:choices|options|answer)\b", p)[0] for p in parts[-2:])


def request_for(spec, question, prefix='', static=False):
    target = spec.targets[0]
    name = target.detector_queries[-1]
    if len(spec.targets) > 1:
        name = ' and '.join(t.detector_queries[-1] for t in spec.targets)
    req = Request(name, target.context_entity or '', 'with' if target.context_entity else '')
    if static:
        return req
    text = clauses(prefix)
    owner = _OWNER.search(text)
    if owner and _safe_context(owner[1], question, name):
        return Request(name, owner[1], 'worn by' if owner[2]=='wearing' else 'held by')
    for match in reversed(list(_CONTEXT.finditer(text))):
        if _safe_context(match[2], question, name):
            return Request(name, match[2], match[1])
    if _DETAIL.search(text) and not IDENTITY.search(text):
        return replace(req, need='detail')
    return req


def parse_reply(raw, fallback, question):
    """Fail closed on malformed requests, changed targets and candidate answers."""
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or set(obj) != {'target','context','relation','need'}:
            return fallback, False
        target, context, relation, need = [obj[k].strip().lower() for k in
                                           ('target','context','relation','need')]
        if target != fallback.target.lower() or need not in ('identify','detail'):
            return fallback, False
        if context and (not _safe_context(context, question, target) or relation not in _RELATIONS):
            return fallback, False
        return Request(target, context, relation if context else '', need), True
    except (ValueError, AttributeError, TypeError):
        return fallback, False


def model_request(engine, image, question, prefix, fallback, gen):
    """One isolated greedy continuation. Never attach its cache to the answering stream."""
    from ..diagnostics.engine import build_single_turn_prompt
    import time
    start = time.perf_counter()
    prompt = (
        'You are a visual locator. Find a nearby object that would help a detector locate the target. '
        'Return ONLY a compact JSON object with all four fields. Do not answer the question. '
        'context must name a different visible object in 1-3 words, never a color, material, answer, '
        'direction or sentence. relation must be near, on, with, held by, worn by, behind, inside, '
        'part of or next to. need must be identify or detail. Examples of the exact format:\n'
        '{"target":"bottle","context":"table","relation":"on","need":"identify"}\n'
        '{"target":"watch","context":"wrist","relation":"on","need":"detail"}\n'
        '{"target":"dog and tree","context":"park","relation":"inside","need":"identify"}\n'
        f'Question: {clean_question(question)}\nObservation: {clauses(prefix)}\nTarget: {fallback.target}')
    text = build_single_turn_prompt(engine.processor, prompt, 1)
    seed = '{"target":' + json.dumps(fallback.target) + ',"context":"'
    text += '\n</think>\n\n' + seed
    inputs = engine._build_inputs(text, [image], max_pixels=gen.max_pixels, min_pixels=gen.min_pixels)
    previous = engine._core.rope_deltas
    tokens = []
    try:
        engine._core.rope_deltas = None
        result = engine.model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                       pad_token_id=engine.tokenizer.eos_token_id)
        tokens = result[0, inputs['input_ids'].shape[1]:].tolist()
    finally:
        engine._core.rope_deltas = previous
    raw = seed + engine.tokenizer.decode(tokens, skip_special_tokens=True)
    request, ok = parse_reply(raw, fallback, question)
    return request, dict(raw=raw, valid=ok, tokens=len(tokens), ms=(time.perf_counter()-start)*1000)
