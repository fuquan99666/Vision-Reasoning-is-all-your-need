"""Prompt variants shared by the behavioural/attention interventions."""

from __future__ import annotations

from ..config import ExperimentConfig
from ..data.base import image_list, text_list
from ..data.prompts import stage2_request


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
