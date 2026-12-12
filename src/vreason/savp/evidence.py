"""Question-only retrieval. No answer, image metadata or benchmark labels enter the parser."""
from __future__ import annotations

import re
from dataclasses import dataclass

_TAIL = re.compile(
    r"(?:^|\s)(?:(?:options?|choices?)\s*:|\([a-j]\)\s+|[a-j][.):]\s+(?=.*\s[b-j][.):]\s)"
    r"|answer (?:with|the following|in|using|only)\b|think step by step|on the last line|please answer\b)",
    re.I | re.S,
)
_COLORS = r"red|orange|yellow|green|blue|purple|pink|white|black|brown|gray|grey|silver|gold|beige|cyan"
_ATTR = r"colou?r|material|type|kind|shape|pose|size|pattern"
_REL = r"on the left or right(?: side)? of|to the left or right of|above or below|below or above|relative to|compared to"
_MOD = re.compile(rf"^(?:{_COLORS}|light|dark|large|small|long|short|wooden|plastic|metal|left|right|striped)$")


@dataclass(frozen=True)
class VisualTarget:
    entity: str
    modifiers: tuple[str, ...]
    context_entity: str | None
    detector_queries: tuple[str, ...]
    semantic_query: str


@dataclass(frozen=True)
class EvidenceSpec:
    evidence_type: str
    targets: tuple[VisualTarget, ...] = ()
    attribute: str | None = None
    relation: str | None = None
    requires_context: bool = False
    confidence: float = 0.0
    parse_source: str = "unsupported"


def clean_question(question: str) -> str:
    # Extract the question before stripping instructions so a leading Hint can't erase it.
    q = re.split(r"\bquestion\s*:", question, flags=re.I)[-1]
    q = re.sub(r"^\s*hint:.*?(?:\n|$)", "", q, flags=re.I)
    q = _TAIL.split(q, maxsplit=1)[0].lower().replace("’", "'")
    q = re.sub(r"\b(?:(?:visible|shown) )?in (?:the|this) (?:image|picture|photo)\b", "", q)
    return " ".join(q.split()).strip(" ?.,:")


def _noun(text: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", text.strip()).strip(" ,.")


def _target(text: str, context: str | None = None) -> VisualTarget | None:
    phrase = _noun(text)
    if "'s " in phrase:
        context, phrase = phrase.rsplit("'s ", 1)
    if not phrase or len(phrase.split()) > 8 or re.search(r"\b(?:or|answer|choices|options)\b|[=<>$\\?]", phrase):
        return None
    if not re.search("[a-z]", phrase) or re.fullmatch(rf"{_ATTR}|object|thing|it|image|picture", phrase):
        return None
    parts = re.split(r"\s+(with|wearing|holding|behind|next to|on|inside|in)\s+", phrase, maxsplit=1)
    words = parts[0].split()
    mods = []
    while len(words) > 1 and _MOD.match(words[0]):
        mods.append(words.pop(0))
    entity = " ".join(words)
    if len(parts) > 1:
        mods.append(" ".join(parts[1:]))
    if context:
        context = _noun(context)
        if len(context.split()) > 8 or re.search(r"\b(?:or|answer|choices|options)\b|[=<>$\\?]", context):
            return None
    semantic = phrase if not context else f"{phrase} associated with {context}"
    return VisualTarget(entity, tuple(mods), context, tuple(dict.fromkeys([entity, phrase])), semantic)


class QuestionEvidenceParser:
    def parse(self, question: str) -> EvidenceSpec:
        q = clean_question(question)
        unknown = EvidenceSpec("unknown")
        if re.search(r"\b(?:how many|count|number of)\b", q):
            return EvidenceSpec("count", parse_source="count")
        if re.search(r"\b(?:chart|graph|diagram|map|average|sum|slope|degrees|triangle|equation|calculate)\b", q):
            return EvidenceSpec("global", parse_source="global")
        m = re.fullmatch(rf"(?:is|are|where (?:is|are)|what is the relative position of) (.+?) ({_REL}) (.+)", q)
        if m:
            a, rel, b = m.groups()
            first, second = _target(a), _target(b)
            if not first or not second or first == second:
                return unknown
            return EvidenceSpec("relation", (first, second), relation=rel,
                                requires_context=True, confidence=1.0, parse_source="pair")

        def single(raw: str, attr: str, source: str, context=None, kind="attribute"):
            target = _target(raw, context)
            if not target:
                return unknown
            return EvidenceSpec(kind, (target,), attribute=attr,
                                requires_context=bool(target.context_entity or any(" " in m for m in target.modifiers)),
                                confidence=1.0 if source != "carrier" else 0.7, parse_source=source)

        m = re.fullmatch(r"(?:what(?:'s| is)?|which) (.*?)(?:written|visible|shown|displayed|printed|indicated) "
                         r"(?:on|in|inside|by) (.+)", q)
        if m and not re.match(rf"({_ATTR})\b", m[1]):
            return single(m[2], m[1].strip() or "text", "text", kind="ocr")
        m = re.fullmatch(r"(?:what is|what's) the (title|time|phone number|number|text) (?:of|on|in) (.+)", q)
        if m:
            return single(m[2], m[1], "text", kind="ocr")
        m = re.fullmatch(rf"is (?:the )?(?:colou?r of )?(.+?) (?:{_COLORS}) or (?:{_COLORS})", q)
        if m:
            return single(m[1], "color", "alternative")
        m = re.fullmatch(r"what (?:type|kind) of (.+?) (?:is|are) (.+?) (?:wearing|holding)", q)
        if m:
            return single(m[1], "type", "owner", m[2])
        m = re.fullmatch(rf"(?:what is|what's) (?:the )?({_ATTR}) of (.+)", q)
        if not m:
            m = re.fullmatch(rf"(?:what|which) ({_ATTR}) (?:is|are) (.+)", q)
        if m:
            raw = m[2]
            owner = re.fullmatch(r"(.+?) of (.+)", raw)
            if owner:
                return single(owner[1], m[1], "owner", owner[2])
            return single(raw, m[1], "property")
        m = re.fullmatch(r"what (?:is (?:the )?|kind of )?(.+?) (?:is )?(?:on|in|inside) (.+)", q)
        if m:
            # A character on a clock or an animal in a poster requires the whole carrier.
            return single(m[2], m[1], "carrier")
        return unknown
