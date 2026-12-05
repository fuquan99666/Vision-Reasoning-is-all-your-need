"""Re-append I_b together with the reflection prompt (Qwen3-VL)."""

from __future__ import annotations

import json
from collections import defaultdict

import torch

from ..core.backends import hf
from ..core.method import BaseMethod, RunContext
from ..core.models.qwen3_vl import attention_modules
from ..core.registry import register_method
from ..plugins.visualswap.dataset import build_visualswap_dataset
from ..plugins.visualswap.prompts import reimage_prompt
from ..plugins.visualswap.records import load_stage_records, select_samples
from ..plugins.visualswap.scoring import score_sample


def _register_capture(model, state: dict, layers: set[int]):
    def pre_hook(m, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        m.config._attn_implementation = (
            "eager" if hs is not None and hs.shape[1] == 1 else "sdpa")

    def fwd_hook(m, args, out):
        if m.layer_idx in layers and out is not None and out[1] is not None:
            w = out[1][0]
            row = w[0, -1]
            run1 = state["run1"]
            run2 = state["run2"]
            s1 = row.index_select(0, torch.tensor(run1, device=row.device)).sum().item()
            s2 = (row.index_select(0, torch.tensor(run2, device=row.device)).sum().item()
                  if run2 else 0.0)
            state["layers"][m.layer_idx]["orig"].append(s1)
            state["layers"][m.layer_idx]["new"].append(s2)

    for m in attention_modules(model):
        m.register_forward_pre_hook(pre_hook, with_kwargs=True)
        m.register_forward_hook(fwd_hook)


def _generate(model, proc, spec, state: dict, prompt, images, cap):
    inputs = hf.build_inputs(proc, prompt, images, "cuda:0")
    runs = hf.image_runs(inputs["input_ids"], spec.image_token_id)
    if not runs:
        raise RuntimeError("no image tokens")
    state["run1"] = runs[0]
    state["run2"] = runs[1] if len(runs) > 1 else []
    state["layers"] = defaultdict(lambda: {"orig": [], "new": []})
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
    layers = sorted(state["layers"])
    n = min(len(state["layers"][l]["orig"]) for l in layers) if layers else 0
    orig = [sum(state["layers"][l]["orig"][i] for l in layers) / len(layers)
            for i in range(n)] if n else []
    new = [sum(state["layers"][l]["new"][i] for l in layers) / len(layers)
           for i in range(n)] if n else []
    return text, orig, new, len(runs)


@register_method("reimage")
class ReimageMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        reimage = cfg.reimage
        ctx.set_gpu()
        conditions = reimage.conditions
        max_fail = reimage.max_fail
        max_ok = reimage.max_ok
        cap = cfg.generation.probe_max_new_tokens
        if cfg.runtime.smoke:
            max_fail, max_ok, cap = 1, 1, 64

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
            "model=%s n=%d (fail=%d, ok=%d) conds=%s cap=%d",
            ctx.model_name, len(samples), len(fails), len(oks), conditions, cap,
        )
        model = hf.load_model(ctx.model_path, gpu=0)

        state = {"run1": [], "run2": [], "layers": {}}
        _register_capture(model, state, set(ctx.spec.trace_layers))
        resume = cfg.runtime.resume
        with ctx.open_output(resume) as f:
            for sid, group in samples:
                s = meta[sid]
                ra = recs[2][sid].output
                for cond in conditions:
                    prompt, images = reimage_prompt(proc, s, ra, cond, cfg)
                    try:
                        text, orig, new, nruns = _generate(
                            model, proc, ctx.spec, state, prompt, images, cap)
                    except Exception as exc:  # noqa: BLE001 - isolate one sample's failure
                        ctx.logger.warning("[error] %s %s: %s", sid, cond, exc)
                        continue
                    score, pred = score_sample(s, text, "exp3")
                    rec = {
                        "id": sid, "group": group, "condition": cond,
                        "score": score, "pred": pred, "output": text,
                        "n_runs": nruns, "steps": len(orig),
                        "orig_mass": sum(orig) / len(orig) if orig else None,
                        "new_mass": sum(new) / len(new) if new else None,
                        "total_mass": (sum(orig) + sum(new)) / len(orig) if orig else None,
                        "orig_first20": sum(orig[:20]) / len(orig[:20]) if orig else None,
                        "orig_last20": sum(orig[-20:]) / len(orig[-20:]) if orig else None,
                        "new_first20": sum(new[:20]) / len(new[:20]) if new else None,
                        "new_last20": sum(new[-20:]) / len(new[-20:]) if new else None,
                        "orig_curve": orig, "new_curve": new,
                        "base_correct": recs[1][sid].score == 1,
                        "probe_correct": recs[3][sid].score == 1,
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    ctx.logger.info(
                        "%s %s %s score=%s orig=%s new=%s runs=%d steps=%d",
                        sid, group, cond, score, rec["orig_mass"], rec["new_mass"],
                        nruns, len(orig),
                    )
        ctx.logger.info("DONE")
