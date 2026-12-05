"""vLLM backend: engine construction and chunked generation."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from pathlib import Path

from ...config import GenerationConfig


def set_gpu(gpu: str | int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def build_llm(model_path: str | Path, cfg: GenerationConfig) -> object:
    from vllm import LLM

    kwargs = {
        "model": str(model_path),
        "trust_remote_code": True,
        "max_model_len": cfg.max_model_len,
        "gpu_memory_utilization": cfg.gpu_mem_util,
        "kv_cache_memory_bytes": cfg.kv_cache_gb * 1024**3,
        "max_num_seqs": cfg.max_num_seqs,
        "limit_mm_per_prompt": {
            "image": cfg.limit_images,
            "video": cfg.limit_videos,
        },
        "mm_processor_kwargs": {
            "max_pixels": cfg.max_pixels,
            "min_pixels": cfg.min_pixels,
        },
    }
    return LLM(**kwargs)


def sampling_params(cfg: GenerationConfig, max_tokens: int | None = None):
    from vllm import SamplingParams

    max_tokens = cfg.max_new_tokens if max_tokens is None else max_tokens
    if cfg.temperature > 0:
        return SamplingParams(
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            presence_penalty=cfg.presence_penalty,
            max_tokens=max_tokens,
        )
    return SamplingParams(temperature=0.0, max_tokens=max_tokens)


def generate_chunked(llm, reqs: list[dict], sp, chunk_size: int, tag: str,
                     logger=None) -> list[str]:
    outs: list[str] = []
    t0 = time.time()
    for start in range(0, len(reqs), max(1, chunk_size)):
        batch = reqs[start: start + chunk_size]
        res = llm.generate(batch, sampling_params=sp)
        outs.extend([r.outputs[0].text.strip() for r in res])
        done = len(outs)
        elapsed = time.time() - t0
        rate = done / max(elapsed, 1e-6) * 60
        msg = f"[{tag}] {done}/{len(reqs)}  {rate:.1f} q/min  {elapsed / 60:.1f} min"
        (logger.info if logger else print)(msg)
    return outs


def run_requests(llm, reqs: Iterable[dict], sp) -> list[str]:
    res = llm.generate(list(reqs), sampling_params=sp)
    return [r.outputs[0].text for r in res]
