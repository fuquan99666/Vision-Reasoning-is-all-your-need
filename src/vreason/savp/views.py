"""Question-scoped CPU evidence pool. Only the selected view is encoded for replay."""
import math
import re
from dataclasses import replace

from .evidence import QuestionEvidenceParser
from .retrieval import expand, pixels


def _window(center_box, size, source_size):
    left, top, right, bottom = center_box
    w, h = size
    x = min(max((left + right - w) // 2, 0), source_size[0] - w)
    y = min(max((top + bottom - h) // 2, 0), source_size[1] - h)
    return x, y, x+w, y+h


def build_views(image, plan, initial, cfg):
    """Keep the admitted target and the exact output grid. Never crop from resized A."""
    if not plan.box:
        return {}
    views = {"A": (plan.box, initial)}
    if len(plan.selected) != 1:
        return views
    left, top, right, bottom = plan.box
    w, h = right-left, bottom-top
    scale = min(1.5, image.width/w, image.height/h)
    context = _window(plan.box, (round(w*scale), round(h*scale)), image.size)
    target = pixels(expand(plan.selected[0].box, .10), image.size)
    scale = max((target[2]-target[0])/w, (target[3]-target[1])/h,
                plan.output_size[0]/(w*cfg.static_max_zoom),
                plan.output_size[1]/(h*cfg.static_max_zoom))
    boxes = {"context": context}
    if scale < 1:
        boxes["detail"] = _window(target, (math.ceil(w*scale), math.ceil(h*scale)), image.size)
    for name, box in boxes.items():
        x, y, u, v = box
        if box == tuple(plan.box) or (name == "detail" and (u-x)*(v-y) >= w*h):
            continue
        if not (x <= target[0] and y <= target[1] and u >= target[2] and v >= target[3]):
            continue
        fraction = (u-x)*(v-y)/(image.width*image.height)
        if fraction > cfg.static_max_area or plan.crop_tokens < cfg.min_density_gain*fraction*plan.global_tokens:
            continue
        crop = replace(plan, box=box).slot(image).crop_img
        if all(crop.tobytes() != other.tobytes() for _, other in views.values()):
            views[name] = box, crop
    return views


_CONTEXT = re.compile(r"\b(?:wearing|holding|carrying|walking with|next to|behind|part of|"
                      r"attached to|standing on|which one|left of|right of|close-up of what looks like)\b", re.I)
_DETAIL = re.compile(r"\b(?:colou?rs?|texture|material|surface|pattern|blurry|shape|logo|printed|cartoon)\b", re.I)


def choose_view(views, prefix, question):
    """Route within a single target, without using option text or predicted values as queries."""
    spec = QuestionEvidenceParser().parse(question)
    if spec.evidence_type != "attribute" or len(spec.targets) != 1:
        return "A", "keep_joint_target"
    clauses = [c.strip() for c in re.split(r"[.!?;\n]+", prefix) if c.strip()]
    text = " ".join(re.split(r"\b(?:options|choices)\b", c, flags=re.I)[0] for c in clauses[-2:])
    if re.search(r"\b(?:so the answer|therefore the answer)\b", text, re.I):
        return "A", "answer_phase"
    # Prefer an explicit owner or scene cue over a repetition of the question's attribute.
    if _CONTEXT.search(text):
        wanted = "context"
    elif _DETAIL.search(text):
        wanted = "detail"
    else:
        return "A", "no_specific_request"
    return (wanted, wanted) if wanted in views else ("A", wanted + "_unavailable")


def compressed_global(image, budget, unit):
    """Snap both sides to the merged patch grid without exceeding budget."""
    from PIL import Image

    ratio = image.width / image.height
    # Search around the ideal width and minimize joint scale and aspect error.
    w, h = math.sqrt(budget * ratio), math.sqrt(budget / ratio)
    cols, rows = min(((i, j) for i in range(1, budget+1) for j in range(1, budget//i+1)),
                     key=lambda ij: (math.log(ij[0]/w)**2 + math.log(ij[1]/h)**2,
                                     -ij[0]*ij[1]))
    return image.resize((cols*unit, rows*unit), Image.Resampling.LANCZOS)
