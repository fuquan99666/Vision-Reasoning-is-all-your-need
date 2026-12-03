"""Main VisualSwap protocol (exp1-4) over vLLM."""

from __future__ import annotations

import json
from pathlib import Path

from ..backends import vllm as V
from ..backends.hf import load_processor
from ..data.prompts import stage1_request, stage2_request, stage4_request
from ..data.records import StageRecord, load_records
from ..data.registry import build_visualswap_dataset
from ..paths import ensure_dir
from ..scoring.visualswap import score_sample
from ..utils.registry import register_method
from .base import BaseMethod, RunContext


def _done(path: Path) -> dict[str, StageRecord]:
    return load_records(path, allow_truncated_tail=True)


@register_method("visualswap")
class VisualSwapMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        ctx.set_gpu()
        out_dir = ensure_dir(ctx.output)
        ds = build_visualswap_dataset(
            cfg.dataset.subset,
            max_samples=cfg.dataset.max_samples,
            data_dir=cfg.dataset.data_dir,
        )
        stages = cfg.protocol.stages
        samples = [ds.get(i) for i in range(len(ds))]
        ctx.logger.info(
            "model=%s subset=%s n=%d stages=%s",
            ctx.model_name, ds.subset, len(samples), stages,
        )

        proc = load_processor(ctx.model_path)
        llm = V.build_llm(ctx.model_path, cfg.generation)
        sp = V.sampling_params(cfg.generation)
        chunk = cfg.generation.chunk_size
        paths = {s: out_dir / f"{ds.subset}_exp{s}.jsonl" for s in (1, 2, 3, 4)}

        def run_stage(stage: int, reqs_fn, which: str, needs: int | None) -> None:
            path = paths[stage]
            done = _done(path)
            todo = [s for s in samples if s["id"] not in done]
            required = _done(paths[needs]) if needs else {}
            missing = [s["id"] for s in todo if needs and s["id"] not in required]
            if missing:
                raise RuntimeError(
                    f"stage{needs} missing {len(missing)} ids; run stage {needs} first"
                )
            ctx.logger.info("[stage%d] pending %d/%d", stage, len(todo), len(samples))
            for start in range(0, len(todo), chunk):
                batch = todo[start: start + chunk]
                reqs = [reqs_fn(s, required) for s in batch]
                texts = V.generate_chunked(llm, reqs, sp, chunk, f"stage{stage}", ctx.logger)
                with open(path, "a", encoding="utf-8") as f:
                    for s, t in zip(batch, texts):
                        sc, pred = score_sample(s, t, which)
                        f.write(json.dumps(
                            {"id": s["id"], "output": t, "pred": pred, "score": sc}
                        ) + "\n")

        if 1 in stages:
            run_stage(1, lambda s, _: stage1_request(proc, s["segments_o"]), "exp1", None)
        if 2 in stages:
            run_stage(2, lambda s, _: stage1_request(proc, s["segments_m"]), "exp2", None)
        if 3 in stages:
            run_stage(
                3,
                lambda s, ra: stage2_request(
                    proc, s["segments_o"], ra[s["id"]].output, cfg),
                "exp3",
                2,
            )
        if 4 in stages:
            run_stage(
                4,
                lambda s, ra: stage4_request(
                    proc, s["segments_o"], ra[s["id"]].output, cfg),
                "exp3",
                2,
            )
        ctx.logger.info("DONE")
