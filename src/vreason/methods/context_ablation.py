"""Probe with only a fraction of R_a retained (paper Sec. 5.4)."""

from __future__ import annotations

import json

from ..core.backends import vllm as V
from ..core.backends.hf import load_processor
from ..core.method import BaseMethod, RunContext
from ..core.records import load_records
from ..core.registry import register_method
from ..plugins.visualswap.dataset import build_visualswap_dataset
from ..plugins.visualswap.prompts import stage2_request, truncate_by_tokens
from ..plugins.visualswap.records import results_dir
from ..plugins.visualswap.scoring import score_sample


@register_method("context_ablation")
class ContextAblationMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        ctx.set_gpu()
        ds = build_visualswap_dataset(
            cfg.dataset.subset, max_samples=cfg.dataset.max_samples
        )
        samples = [ds.get(i) for i in range(len(ds))]
        ra_path = results_dir(ctx.model_name) / f"{ds.subset}_exp2.jsonl"
        if not ra_path.exists():
            raise FileNotFoundError(
                f"{ra_path} not found; run the `visualswap` method first."
            )
        ra = {record_id: record.output for record_id, record in load_records(ra_path).items()}
        ratios = cfg.context_ablation.ratios
        proc = load_processor(ctx.model_path)

        resume = cfg.runtime.resume
        done = ctx.done_keys(fields=("id", "ratio")) if resume else {}
        todo = [
            (s, float(r)) for s in samples for r in ratios
            if (s["id"], float(r)) not in done
        ]
        ctx.logger.info(
            "model=%s n=%d ratios=%s pending=%d",
            ctx.model_name, len(samples), ratios, len(todo),
        )
        if not todo:
            return

        llm = V.build_llm(ctx.model_path, cfg.generation)
        sp = V.sampling_params(cfg.generation)
        chunk = cfg.generation.chunk_size
        reqs, meta = [], []
        for s, ratio in todo:
            ra_t, rlen = truncate_by_tokens(proc.tokenizer, ra[s["id"]], ratio)
            reqs.append(stage2_request(proc, s["segments_o"], ra_t, cfg))
            meta.append((s, ratio, rlen))
        texts = V.generate_chunked(llm, reqs, sp, chunk, "context", ctx.logger)

        with ctx.open_output(resume) as f:
            for (s, ratio, rlen), text in zip(meta, texts):
                score, pred = score_sample(s, text, "exp3")
                f.write(json.dumps({
                    "id": s["id"], "ratio": ratio, "ra_tokens": rlen,
                    "output": text, "pred": pred, "score": score,
                }) + "\n")
        ctx.logger.info("DONE")
