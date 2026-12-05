"""Prompt construction for the VisualSwap stages.

Stage 1/2 wrap a user turn; stage 3 re-opens the assistant turn with
``R_a + P``; stage 4 closes ``R_a`` then asks the user to re-examine. Prompt
strings and the thinking marker come from :class:`ExperimentConfig`.
"""

from __future__ import annotations

from typing import Any

from ...config import ExperimentConfig
from ...core.data import Segment, image_list, segments_to_content, text_list


def _wrap(processor, messages: list[dict], add_generation_prompt: bool) -> str:
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def _strip_assistant_end(prompt: str) -> str:
    prompt = prompt.strip()
    if "<|im_end|>" in prompt:
        prompt = prompt.rpartition("<|im_end|>")[0]
    return prompt


def _request(prompt: str, images: list[Any]) -> dict:
    req: dict[str, Any] = {"prompt": prompt}
    if images:
        req["multi_modal_data"] = {"image": images if len(images) > 1 else images[0]}
    return req


def stage1_request(processor, segments: list[Segment]) -> dict:
    content, images = segments_to_content(segments)
    prompt = _wrap(processor, [{"role": "user", "content": content}], True)
    return _request(prompt, images)


def stage2_request(
    processor, segments_orig: list[Segment], reasoning: str, cfg: ExperimentConfig
) -> dict:
    """Probe prompt: [user I_b Q][assistant R_a + P] (P starts the continuation)."""
    content, images = segments_to_content(segments_orig)
    prefill = cfg.protocol.prefill_prompt
    prompt = _wrap(
        processor,
        [
            {"role": "user", "content": content},
            {"role": "assistant", "content": reasoning + "\n\n" + prefill},
        ],
        False,
    )
    prompt = _strip_assistant_end(prompt)
    if cfg.model.think_end in prompt:
        prompt = prompt.split(cfg.model.think_end)[0].strip() + "\n" + prefill
    return _request(prompt, images)


def stage4_request(
    processor, segments_orig: list[Segment], reasoning: str, cfg: ExperimentConfig
) -> dict:
    """Multi-turn: close R_a as an assistant turn, then a new user turn."""
    content, images = segments_to_content(segments_orig)
    prompt = _wrap(
        processor,
        [
            {"role": "user", "content": content},
            {"role": "assistant", "content": reasoning},
            {
                "role": "user",
                "content": [{"type": "text", "text": cfg.protocol.multiturn_prompt}],
            },
        ],
        True,
    )
    return _request(prompt, images)


def truncate_by_tokens(tokenizer, text: str, ratio: float) -> tuple[str, int]:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if ratio <= 0:
        return "", 0
    k = max(1, round(len(ids) * ratio))
    return tokenizer.decode(ids[:k], skip_special_tokens=False), k


def reimage_prompt(processor, sample: dict, reasoning: str, condition: str,
                   cfg: ExperimentConfig) -> tuple[str, list]:
    """Return ``(prompt, images)`` for one image re-appending condition.

    ``same_before`` inserts the image span inside the assistant turn before ``P``;
    ``same_after`` appends it after the probe prompt; ``user_turn`` opens a new
    user turn that repeats image + ``P``.
    """
    image = image_list(sample["segments_o"])[0]
    question = text_list(sample["segments_o"])[0]
    prefill = cfg.protocol.prefill_prompt
    image_seq = cfg.protocol.image_sequence
    if condition == "probe":
        req = stage2_request(processor, sample["segments_o"], reasoning, cfg)
        return req["prompt"], [image]
    if condition == "same_before":
        req = stage2_request(
            processor, sample["segments_o"], reasoning + "\n\n" + image_seq, cfg
        )
        return req["prompt"], [image, image]
    if condition == "same_after":
        req = stage2_request(processor, sample["segments_o"], reasoning, cfg)
        return req["prompt"] + "\n\n" + image_seq, [image, image]
    if condition == "user_turn":
        first = [{"type": "image"}, {"type": "text", "text": question}]
        second = [{"type": "image"}, {"type": "text", "text": prefill}]
        prompt = processor.apply_chat_template(
            [
                {"role": "user", "content": first},
                {"role": "assistant", "content": reasoning},
                {"role": "user", "content": second},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt, [image, image]
    raise ValueError(f"unknown reimage condition {condition!r}")
