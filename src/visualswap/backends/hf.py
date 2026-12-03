"""HuggingFace backend used by the attention / intervention methods."""

from __future__ import annotations

from pathlib import Path

import torch


def load_processor(model_path: str | Path):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)


def load_model(model_path: str | Path, gpu: str | int = 0,
               attn_implementation: str | None = None):
    from transformers import AutoModelForImageTextToText as Cls

    impl = attn_implementation or "sdpa"
    model = Cls.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": f"cuda:{gpu}"},
        attn_implementation=impl,
    )
    model.eval()
    return model


def device_name(gpu: str | int = 0) -> str:
    return f"cuda:{gpu}"


def build_inputs(processor, prompt: str, images, device: str = "cuda:0") -> dict:
    kwargs = {"text": [prompt], "return_tensors": "pt"}
    if images is not None:
        kwargs["images"] = images if isinstance(images, list) else [images]
    inputs = processor(**kwargs)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def tokenize(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def decode_new(processor, out: torch.Tensor, prompt_len: int) -> str:
    return processor.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)


def generate(model, processor, prompt: str, images, max_new_tokens: int,
             temperature: float = 0.1, top_p: float = 1.0, top_k: int = 0,
             device: str = "cuda:0", seed: int = 0) -> tuple[str, dict]:
    inputs = build_inputs(processor, prompt, images, device)
    torch.manual_seed(seed)
    do_sample = temperature is not None and temperature > 0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": processor.tokenizer.eos_token_id,
        "pad_token_id": processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    prompt_len = int(inputs["input_ids"].shape[1])
    return decode_new(processor, out, prompt_len), {
        "input_tokens": prompt_len,
        "tokens": int(out.shape[1] - prompt_len),
        "inputs": inputs,
    }


def image_runs(input_ids: torch.Tensor, image_token_id: int) -> list[list[int]]:
    """Contiguous runs of image placeholder positions in ``input_ids``."""
    pos = (input_ids[0] == image_token_id).nonzero().flatten().tolist()
    runs: list[list[int]] = []
    for p in pos:
        if not runs or p != runs[-1][-1] + 1:
            runs.append([p])
        else:
            runs[-1].append(p)
    return runs


def image_positions(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    return (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]


def attention_modules(model) -> list:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention

    return [m for m in model.modules() if isinstance(m, Qwen3VLTextAttention)]


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_available() -> bool:
    return torch.cuda.is_available()
