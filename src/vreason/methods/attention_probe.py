"""Teacher-forced attention tracing over stored VisualSwap continuations.

The continuation is replayed token by token so the captured image attention
corresponds to the model's actual response, not a fresh sample.
"""

from __future__ import annotations

import json
from collections import defaultdict

import torch

from ..core.backends import hf
from ..core.method import BaseMethod, RunContext
from ..core.models.qwen3_vl import attention_modules
from ..core.registry import register_method
from ..plugins.visualswap.dataset import build_visualswap_dataset
from ..plugins.visualswap.prompts import (
    stage1_request,
    stage2_request,
    stage4_request,
    truncate_by_tokens,
)
from ..plugins.visualswap.records import load_stage_records, select_samples


def trace_once(model, proc, spec, prompt, images, cont_text, layers, max_steps, device):
    inputs = hf.build_inputs(proc, prompt, images, device)
    input_ids = inputs["input_ids"]
    tok = proc.tokenizer
    cont_ids = hf.tokenize(tok, cont_text)[:max_steps]
    img_pos = hf.image_positions(input_ids, spec.image_token_id)
    if len(img_pos) == 0:
        raise RuntimeError("no image tokens found in prompt")

    capture: dict[int, list[float]] = defaultdict(list)
    layers = set(layers)

    def fwd_hook(mod, args, out):
        if getattr(mod, "layer_idx", None) in layers and out is not None and out[1] is not None:
            w = out[1][0]
            capture[mod.layer_idx].append(
                w[0, -1].index_select(0, img_pos.to(w.device)).sum().item()
            )

    hooks = []
    def pre_hook(m, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        m.config._attn_implementation = (
            "eager" if hs is not None and hs.shape[1] == 1 else "sdpa")

    for mod in attention_modules(model):
        hooks.append(mod.register_forward_pre_hook(pre_hook, with_kwargs=True))
        hooks.append(mod.register_forward_hook(fwd_hook))

    full = input_ids
    try:
        with torch.no_grad():
            cp = torch.arange(full.shape[1], device=device)
            mi = model.prepare_inputs_for_generation(
                input_ids=full, past_key_values=None,
                attention_mask=torch.ones_like(full), cache_position=cp,
                use_cache=True, pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
            )
            out = model(**mi, output_attentions=False)
            cache = out.past_key_values
            for t in cont_ids:
                cp = torch.tensor([full.shape[1]], device=device)
                mi = model.prepare_inputs_for_generation(
                    input_ids=full, past_key_values=cache,
                    attention_mask=torch.ones_like(full), cache_position=cp,
                    use_cache=True, pixel_values=inputs.get("pixel_values"),
                    image_grid_thw=inputs.get("image_grid_thw"),
                )
                out = model(**mi, output_attentions=False)
                cache = out.past_key_values
                full = torch.cat([full, torch.tensor([[t]], device=device)], dim=1)
    finally:
        for h in hooks:
            h.remove()

    per_layer = {l: capture.get(l, []) for l in layers}
    lengths = [len(v) for v in per_layer.values()]
    n = min(lengths) if lengths else 0
    mean = [
        sum(per_layer[l][i] for l in layers) / len(layers) for i in range(n)
    ]
    return {
        "prompt_len": int(input_ids.shape[1]),
        "image_tokens": len(img_pos),
        "cont_tokens": len(cont_ids),
        "layers": sorted(layers),
        "scores": {str(l): per_layer[l][:n] for l in layers},
        "mean_scores": mean,
    }


@register_method("attention_probe")
class AttentionProbeMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        probe = cfg.attention_probe
        ctx.set_gpu()
        device = hf.device_name(0)
        layers = list(probe.layers or ctx.spec.trace_layers)
        max_fail = probe.max_fail
        max_ok = probe.max_ok
        max_steps = probe.max_steps
        max_ra_tokens = probe.max_ra_tokens
        if cfg.runtime.smoke:
            max_fail, max_ok, max_steps = 2, 2, 6

        proc = hf.load_processor(ctx.model_path)
        ds = build_visualswap_dataset(cfg.dataset.subset)
        meta = {ds.id(i): ds.get(i) for i in range(len(ds))}
        recs = load_stage_records(ctx.model_name, subset=ds.subset)
        fails, oks = select_samples(
            recs, max_fail, max_ok, tokenizer=proc.tokenizer,
            max_tokens=max_ra_tokens, need_exp2=True, length_exp=2,
        )
        samples = fails + oks
        ctx.logger.info(
            "model=%s samples=%d layers=%s mode=%s",
            ctx.model_name, len(samples), layers, probe.mode,
        )
        model = hf.load_model(ctx.model_path, gpu=0)

        resume = cfg.runtime.resume
        done = ctx.done_keys(fields=("sample_id", "condition")) if resume else {}
        with ctx.open_output(resume) as f:
            for sid in samples:
                s = meta[sid]
                ra = recs[2][sid].output
                base_ok = recs[1][sid].score == 1
                probe_ok = recs[3][sid].score == 1
                mt_rec = recs.get(4, {}).get(sid)
                mt_ok = (mt_rec.score == 1) if mt_rec else None
                if probe.mode == "main":
                    conds = [("baseline", stage1_request(proc, s["segments_o"]),
                              recs[1][sid].output, 1.0)]
                    conds.append(("probe",
                                  stage2_request(proc, s["segments_o"], ra, cfg),
                                  recs[3][sid].output, 1.0))
                    if mt_rec:
                        conds.append(("multiturn",
                                      stage4_request(proc, s["segments_o"], ra, cfg),
                                      mt_rec.output, 1.0))
                else:
                    conds = []
                    for ratio in probe.ratios:
                        ra_t, _ = truncate_by_tokens(proc.tokenizer, ra, ratio)
                        conds.append((f"ratio{ratio:g}",
                                      stage2_request(proc, s["segments_o"], ra_t, cfg),
                                      recs[3][sid].output, ratio))

                for cond, req, cont, ratio in conds:
                    if not cont or (sid, cond) in done:
                        continue
                    images = req.get("multi_modal_data", {}).get("image")
                    try:
                        tr = trace_once(model, proc, ctx.spec, req["prompt"], images,
                                        cont, layers, max_steps, device)
                    except Exception as exc:  # noqa: BLE001 - isolate one sample's failure
                        ctx.logger.warning("[error] %s %s: %s", sid, cond, exc)
                        continue
                    rec = {
                        "model": ctx.model_name, "sample_id": sid, "condition": cond,
                        "ratio": ratio, "base_correct": base_ok,
                        "probe_correct": probe_ok, "multiturn_correct": mt_ok,
                        "ra_tokens": len(hf.tokenize(proc.tokenizer, ra)),
                        **tr,
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                ctx.logger.info("done %s", sid)
        ctx.logger.info("DONE")
