"""Dynamic per-head image-attention floor during probe decoding (Qwen3-VL)."""

from __future__ import annotations

import json

import torch

from ..core.backends import hf
from ..core.method import BaseMethod, RunContext
from ..core.models.qwen3_vl import (
    QwenAttentionState,
    install_floored,
    register_hooks,
)
from ..core.registry import register_method
from ..plugins.visualswap.dataset import build_visualswap_dataset
from ..plugins.visualswap.prompts import reimage_prompt
from ..plugins.visualswap.records import load_stage_records, select_samples
from ..plugins.visualswap.scoring import score_sample


def _generate(model, proc, spec, state: QwenAttentionState, prompt, images, cap):
    inputs = hf.build_inputs(proc, prompt, images, "cuda:0")
    runs = hf.image_runs(inputs["input_ids"], spec.image_token_id)
    if not runs:
        raise RuntimeError("no image tokens")
    run1 = runs[0]
    run2 = runs[1] if len(runs) > 1 else []
    state.reset(image_pos=torch.tensor(run1 + run2, device="cuda:0"),
                run1=run1, run2=run2)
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
    return text, len(runs)


def _curves(state: QwenAttentionState, layers: list[int]):
    if not all(state.floor_log.get(l) for l in layers):
        return [], [], [], []
    n = min(len(state.floor_log[l]) for l in layers)
    pre = [sum(state.floor_log[l][i][0] for l in layers) / len(layers) for i in range(n)]
    post = [sum(state.floor_log[l][i][1] for l in layers) / len(layers) for i in range(n)]
    orig = [sum(state.floor_log[l][i][2] for l in layers) / len(layers) for i in range(n)]
    new = [sum(state.floor_log[l][i][3] for l in layers) / len(layers) for i in range(n)]
    return pre, post, orig, new


@register_method("attention_floor")
class AttentionFloorMethod(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        cfg = ctx.cfg
        floor = cfg.attention_floor
        ctx.set_gpu()
        tau = floor.tau
        cap = cfg.generation.probe_max_new_tokens
        trace = list(ctx.spec.trace_layers)
        reimage_cond = floor.reimage_condition or (
            "same_before" if "Instruct" in ctx.model_name else "user_turn"
        )
        all_conds = {
            "probe": ("probe", False, None),
            "probe_floor_mid": ("probe", True, set(trace)),
            "probe_floor_all": ("probe", True, None),
            "reimage": (reimage_cond, False, None),
            "reimage_floor_mid": (reimage_cond, True, set(trace)),
            "reimage_floor_all": (reimage_cond, True, None),
        }
        names = floor.conditions or tuple(all_conds)
        conds = [(name, *all_conds[name]) for name in names]

        proc = hf.load_processor(ctx.model_path)
        ds = build_visualswap_dataset(cfg.dataset.subset)
        meta = {ds.id(i): ds.get(i) for i in range(len(ds))}
        recs = load_stage_records(ctx.model_name, subset=ds.subset)
        if floor.all_samples:
            ids = sorted(set(recs[1]) & set(recs[2]) & set(recs[3]))
            samples = []
            for i in ids:
                if recs[1][i].score == 1 and recs[3][i].score == 0:
                    samples.append((i, "fail"))
                elif recs[1][i].score == 1 and recs[3][i].score == 1:
                    samples.append((i, "ok"))
                else:
                    samples.append((i, "other"))
        else:
            fails, oks = select_samples(
                recs, floor.max_fail, floor.max_ok,
                tokenizer=proc.tokenizer, max_tokens=cap, need_exp2=True, length_exp=3,
            )
            samples = [(i, "fail") for i in fails] + [(i, "ok") for i in oks]
        if cfg.runtime.smoke:
            cap = 64
            samples = samples[:2]
        samples = ctx.shard(samples)

        ctx.logger.info(
            "model=%s n=%d tau=%s reimage=%s cap=%d",
            ctx.model_name, len(samples), tau, reimage_cond, cap,
        )
        model = hf.load_model(ctx.model_path, gpu=0)
        state = QwenAttentionState()
        install_floored(state)
        register_hooks(model, state, eager_layers=set(trace), trace_layers=None)

        resume = cfg.runtime.resume
        done = ctx.done_keys(fields=("id", "condition")) if resume else {}
        with ctx.open_output(resume) as f:
            for sid, group in samples:
                s = meta[sid]
                ra = recs[2][sid].output
                for cname, base_cond, active, layers in conds:
                    if (sid, cname) in done:
                        continue
                    prompt, images = reimage_prompt(proc, s, ra, base_cond, cfg)
                    state.floor = active
                    state.tau = tau
                    state.floor_layers = layers
                    state.amplify = False
                    try:
                        text, nruns = _generate(model, proc, ctx.spec, state,
                                                prompt, images, cap)
                    except Exception as exc:  # noqa: BLE001 - isolate one sample's failure
                        ctx.logger.warning("[error] %s %s: %s", sid, cname, exc)
                        continue
                    pre, post, orig, new = _curves(state, trace)
                    score, pred = score_sample(s, text, "exp3")
                    rec = {
                        "id": sid, "group": group, "condition": cname,
                        "score": score, "pred": pred, "output": text,
                        "tau": tau, "floor_active": active,
                        "floor_layers": "all" if layers is None else "mid",
                        "n_runs": nruns, "steps": len(pre),
                        "pre_mass": sum(pre) / len(pre) if pre else None,
                        "post_mass": sum(post) / len(post) if post else None,
                        "orig_mass": sum(orig) / len(orig) if orig else None,
                        "new_mass": sum(new) / len(new) if new else None,
                        "floor_frac": (sum(1 for a, b in zip(pre, post) if b > a + 1e-6)
                                       / len(pre) if pre else None),
                        "pre_curve": pre, "post_curve": post,
                        "orig_curve": orig, "new_curve": new,
                        "base_correct": recs[1][sid].score == 1,
                        "probe_correct": recs[3][sid].score == 1,
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    ctx.logger.info(
                        "%s %s %s score=%s pre=%s post=%s floor=%s",
                        sid, group, cname, score, rec["pre_mass"], rec["post_mass"],
                        rec["floor_frac"],
                    )
        ctx.logger.info("DONE")
