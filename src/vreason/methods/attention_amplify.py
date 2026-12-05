"""Multiply image-token attention by alpha during probe decoding (Qwen3-VL)."""

from __future__ import annotations

import json

import torch

from ..core.backends import hf
from ..core.method import BaseMethod, RunContext
from ..core.models.qwen3_vl import (
    QwenAttentionState,
    install_amplified,
    register_hooks,
)
from ..core.registry import register_method
from ..plugins.visualswap.dataset import build_visualswap_dataset
from ..plugins.visualswap.prompts import stage2_request
from ..plugins.visualswap.records import load_stage_records, select_samples
from ..plugins.visualswap.scoring import score_sample


def _generate(model, proc, spec, state: QwenAttentionState, prompt, images, cap):
    inputs = hf.build_inputs(proc, prompt, images, "cuda:0")
    pos = hf.image_positions(inputs["input_ids"], spec.image_token_id)
    if len(pos) == 0:
        raise RuntimeError("no image tokens")
    state.reset(image_pos=pos)
    torch.manual_seed(0)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=cap, do_sample=True, temperature=0.1,
            top_p=1.0, top_k=0,
            eos_token_id=proc.tokenizer.eos_token_id,
            pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id,
        )
    prompt_len = int(inputs["input_ids"].shape[1])
    text = proc.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
    steps = [x for l in sorted(state.trace) for x in state.trace[l]]
    mass = sum(steps) / len(steps) if steps else None
    return text, mass, len(steps)


@register_method("attention_amplify")
class AttentionAmplifyMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        amp = cfg.attention_amplify
        ctx.set_gpu()
        cap = cfg.generation.probe_max_new_tokens
        alphas = amp.alphas
        max_fail = amp.max_fail
        max_ok = amp.max_ok
        if cfg.runtime.smoke:
            max_fail, max_ok, cap = 1, 1, 96

        proc = hf.load_processor(ctx.model_path)
        ds = build_visualswap_dataset(cfg.dataset.subset)
        meta = {ds.id(i): ds.get(i) for i in range(len(ds))}
        recs = load_stage_records(ctx.model_name, subset=ds.subset)
        fails, oks = select_samples(
            recs, max_fail, max_ok, tokenizer=proc.tokenizer,
            max_tokens=cap, need_exp2=True, length_exp=3,
        )
        samples = [(i, "fail") for i in fails] + [(i, "ok") for i in oks]
        ctx.logger.info(
            "model=%s n=%d (fail=%d, ok=%d) alphas=%s cap=%d",
            ctx.model_name, len(samples), len(fails), len(oks), alphas, cap,
        )
        model = hf.load_model(ctx.model_path, gpu=0)
        state = QwenAttentionState()
        install_amplified(state)
        register_hooks(model, state, eager_layers=None,
                       trace_layers=set(ctx.spec.trace_layers))

        resume = cfg.runtime.resume
        done = ctx.done_keys(fields=("id", "condition")) if resume else {}
        with ctx.open_output(resume) as f:
            for sid, group in samples:
                s = meta[sid]
                req = stage2_request(proc, s["segments_o"], recs[2][sid].output, cfg)
                images = req["multi_modal_data"]["image"]
                conds = [("normal", None)] + [(f"alpha{a:g}", a) for a in alphas]
                for name, alpha in conds:
                    if (sid, name) in done:
                        continue
                    state.amplify = alpha is not None
                    state.alpha = alpha if alpha is not None else 1.0
                    text, mass, nsteps = _generate(
                        model, proc, ctx.spec, state, req["prompt"], images, cap)
                    score, pred = score_sample(s, text, "exp3")
                    rec = {
                        "id": sid, "group": group, "condition": name,
                        "alpha": state.alpha, "score": score, "pred": pred,
                        "output": text, "mass": mass, "steps": nsteps,
                        "base_correct": recs[1][sid].score == 1,
                        "probe_correct": recs[3][sid].score == 1,
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    ctx.logger.info(
                        "%s %s %s score=%s mass=%s steps=%d",
                        sid, group, name, score, mass, nsteps,
                    )
        ctx.logger.info("DONE")
