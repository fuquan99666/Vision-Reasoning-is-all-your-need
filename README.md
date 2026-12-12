# Vision Reasoning inference framework

> **SAVER-Active / SAVER-Full**　[版本入口、复现命令与 VLM 视觉推理观察](docs/savp_handoff/SAVER_VLM_OBSERVATIONS.md) · [实验明细](docs/savp_handoff/SAVER_DYNAMIC_SEARCH.md)

A small, typed inference framework for vision-language models. The **core**
owns model loading, generation, record validation, configuration and the
method lifecycle; **algorithms are plugins** registered by name. The original
VisualSwap study is kept as one plugin (`plugins/visualswap`) rather than as
the package itself, so new protocols, datasets and interventions can be added
without touching the base inference path.

There is no training stage; everything runs at inference.

## Layout

```
Code/
  data/  models/  results/        artifact roots (placeholders, see READMEs)
  src/vreason/
    config.py                     typed core config + plugin section registry
    cli.py                        python -m vreason {list,check,run,summarize,rescore}
    paths.py                      VREASON_ROOT-relative paths
    core/
      backends/
        hf.py                     processor/model loading, generation, token helpers
        vllm.py                   vLLM engine + chunked batched generation
      models/
        spec.py                   resolved ModelSpec (token id, trace layers, ...)
        qwen3_vl.py               Qwen3-VL eager-attention capture / floor / amplify
      data.py                     image/text segment helpers
      method.py                   RunContext + BaseMethod
      records.py                  validated StageRecord JSONL loading
      registry.py                 method/analysis registries
      stats.py                    bootstrap/t-test helpers
    methods/                      algorithm plugins (registered by name)
      config.py                   typed config sections for each method
      attention_amplify.py
      attention_floor.py
      attention_probe.py
      context_ablation.py
      reimage.py
    plugins/
      __init__.py                 lazy analysis catalogue
      visualswap/
        config.py                 protocol section
        dataset.py                VS-Bench parquet + original TSV -> samples
        prompts.py                exp1-exp4 prompt layouts + re-image prompts
        parsers.py / scoring.py   answer parsing and exp1/2/3 scoring
        protocol.py               main exp1-exp4 protocol (a method plugin)
        records.py                result path layout + sample selection
        analysis.py               table generation
        rescore.py                offline re-scoring
    utils/                        logging + JSONL helpers
```

## Protocol (VisualSwap plugin)

For a sample with original image `I_b`, modified image `I_a`, question `Q` and
swapped-image reasoning `R_a`:

| stage | call | gold |
|---|---|---|
| exp1 | `M(I_b, Q)` | original answer |
| exp2 | `M(I_a, Q)` → `R_a` | modified answer |
| exp3 | `M(I_b, Q, R_a + P)` | original answer |
| exp4 | close `R_a`, then "Check the image again and re-examine." | original answer |

`P` is the prefill "Wait, let me check the figure again…". exp3 keeps the
original image, so a correct exp1 that turns wrong after `R_a` is the
*inertia* failure the paper studies. exp2 must be scored against the modified
answer.

## Install

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

For tests and summaries only, `pip install -e ".[core]"` plus
`pip install pytest` is enough; torch/vLLM stay lazy.

## Artifacts

Set `VREASON_ROOT` to relocate `data/`, `models/` and `results/` without
editing code. See [data/README.md](data/README.md) and
[models/README.md](models/README.md).

```bash
python -m vreason check      # paths + optional dependency probe
```

## Base VLM inference

The minimal batched path used by the protocol is three vLLM calls:

```python
from vreason.config import load_experiment_config
from vreason.core.backends import vllm

cfg = load_experiment_config("my_run.json")
llm = vllm.build_llm("models/Qwen3-VL-8B-Instruct", cfg.generation)
sp = vllm.sampling_params(cfg.generation)
texts = vllm.generate_chunked(llm, requests, sp, cfg.generation.chunk_size, "demo")
```

`requests` is a list of `{"prompt": ..., "multi_modal_data": {"image": ...}}`
dictionaries. For attention inspection, the HF path is:

```python
from vreason.core.backends import hf

processor = hf.load_processor("models/Qwen3-VL-8B-Instruct")
model = hf.load_model("models/Qwen3-VL-8B-Instruct", gpu=0)
text, info = hf.generate(model, processor, prompt, images, max_new_tokens=512)
```

Model-specific attention hooks live in `core/models/qwen3_vl.py`; algorithms
consume `ctx.spec` and the generic `hf` helpers rather than duplicating them.

## Quick start

```bash
python -m vreason list

# main protocol (resumable)
python -m vreason run visualswap \
  --model Qwen3-VL-8B-Instruct \
  --output results/visualswap/Qwen3-VL-8B-Instruct \
  --gpu 0 --set dataset.subset=MathVista_MINI

# mechanism runs read the saved generations
python -m vreason run attention_probe --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_attention/Qwen3-VL-8B-Thinking.jsonl \
  --set dataset.subset=MathVista_MINI attention_probe.mode=main

python -m vreason run reimage --model Qwen3-VL-8B-Instruct \
  --output results/visualswap_reimage/Qwen3-VL-8B-Instruct.jsonl

# tables without a GPU
python -m vreason summarize visualswap --root results/visualswap
```

## Configuration

Core sections are `dataset`, `model`, `runtime`, `generation`. Methods and
plugins contribute frozen dataclass sections at import time
(`attention_floor`, `attention_amplify`, `attention_probe`,
`context_ablation`, `reimage`, `protocol`). Methods still read typed
attributes such as `ctx.cfg.attention_floor.tau`.

A JSON file or `--set` override uses dotted paths; unknown keys and wrong
types fail before any model is loaded:

```json
{
  "dataset": {"subset": "MathVision", "max_samples": 100},
  "generation": {"chunk_size": 8, "temperature": 0.0},
  "attention_floor": {"tau": 0.08, "conditions": ["probe", "probe_floor_all"]}
}
```

```bash
python -m vreason run attention_floor --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_floor/Qwen3-VL-8B-Thinking.jsonl \
  --config my_run.json --set generation.probe_max_new_tokens=256

# list values use JSON syntax; quote the whole override in the shell
python -m vreason run attention_floor --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_floor/Qwen3-VL-8B-Thinking.jsonl \
  --set 'attention_floor.conditions=["probe","probe_floor_mid"]'
```

Saved generations consumed by methods and summaries are validated into
`StageRecord` (`id`, `output`, `score`, `pred`, plus preserved extra fields)
when they are loaded. A malformed line or changed field type reports
`path:line` immediately, before the model is loaded. Resuming the main
protocol ignores one truncated final line (no trailing newline), since a
killed writer leaves it behind; all complete lines are still validated.

## Methods

| name | kind | what it runs |
|---|---|---|
| `visualswap` | protocol plugin | exp1-exp4 over vLLM |
| `context_ablation` | request transform | probe with 0/25/50/75/100% of `R_a` |
| `attention_probe` | trace probe | teacher-forced image-attention trace |
| `reimage` | request + capture | re-append `I_b` before/after `P` or in a new user turn |
| `attention_floor` | attention transform | per-head dynamic image-attention floor |
| `attention_amplify` | attention transform | multiply image attention by `alpha` |
| `diag_perturb` | diagnostics (Exp 2-3) | clean / no-image / Gaussian noise / random & saliency occlusion |
| `diag_repeat` | diagnostics (Exp 4) | repeat input image 1/2/3/5x with per-copy attention |
| `diag_inject` | diagnostics (Exp 5-8) | periodic text / vision / combo / random-token injection |
| `naive_prompt` | naive mitigation (M1) | query-before-image input reversal + visual-first `<think>` prefill |
| `naive_head_floor` | naive mitigation (M2) | sink-immune visual-head relative floor (`causal_delta` / `value_norm`, `gamma=0.5`) |
| `naive_cot_window` | naive mitigation (M3) | StreamingLLM Pre-RoPE hard CoT window (`256/512/784`) & soft `-1` bias (`W=512`), 4 decode sinks |
| `naive_mrope` | naive mitigation (M4) | MRoPE 4A fractional step (all / T-only `0.25`) & 4B in-place image Key refresh (`N=256` + fallback) |
| `naive_vcd` | naive mitigation (M5) | shared-KV image-masked Visual Contrastive Decoding (`alpha=0.5`, `beta=0.1` safety valve) |
| `savp_cot` | SAVP-CoT (`feat/zyy`) | Saliency-Anchored Visual Pool + self-calibrating early-stop/reset + 3D M-RoPE + APCD |
| `savp_calib` | SAVP Stage-0 (`feat/zyy`) | standalone saliency sanity check & H1 Youden's J ROC threshold calibration |

For the `Qwen3-VL-8B-Thinking` diagnostic suite (benchmarks `V*Bench`, `HRBench-8K`, `MathVista_MINI`, multi-depth region & 2D spatial attention tracing, and one-click plotting), see:
- [docs/diag_handoff/EXPERIMENT_GROUP_GUIDE.md](docs/diag_handoff/EXPERIMENT_GROUP_GUIDE.md)
- [docs/diag_handoff/DATASET_AND_OUTPUT_INTERFACE.md](docs/diag_handoff/DATASET_AND_OUTPUT_INTERFACE.md)

For the five training-free naive visual-attention mitigation methods (`feat/naive-solutions`), see:
- [docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md](docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md)
- [docs/naive_handoff/METHOD_DESIGN_AND_API.md](docs/naive_handoff/METHOD_DESIGN_AND_API.md)

For the **SAVP-CoT** multi-stage framework (`feat/zyy`, Stage 0-4 + H1-H5 anti-heuristic validation), see:
- [docs/savp_handoff/README.md](docs/savp_handoff/README.md)
- [docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md](docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md)
- [docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md](docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md)

The three attention/intervention methods hook Qwen's eager attention path.
The algorithms live in `methods/`; VisualSwap-specific data, prompts and
scoring live in `plugins/visualswap/`.

## Adding a method

A method is a class with `run(ctx)`, registered by name and listed in
`METHOD_MODULES` so `list` stays import-light:

```python
# src/vreason/methods/my_probe.py
from ..core.method import BaseMethod, RunContext
from ..core.registry import register_method

@register_method("my_probe")
class MyProbe(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        ctx.set_gpu()
        cfg = ctx.cfg
        # ctx.output, ctx.spec, ctx.shard(...), ctx.done_keys(...), ctx.open_output(...)
```

Add `"my_probe": "vreason.methods.my_probe"` to `METHOD_MODULES`, and add a
frozen dataclass section in `methods/config.py` (or a plugin config) with
`register_section("my_probe", MyProbeConfig)`. Keep heavy imports inside
`run` so `vreason list` stays cheap.

## Plugins

`src/vreason/plugins/visualswap/` owns everything specific to the paper:
dataset decoding, prompt layouts, scoring, result paths and the main
protocol. A new task/plugin should provide its own sample builder, prompt
builder, scorer and (optionally) a `protocol` method plugin. The core does not
import a plugin unless `plugins/__init__.py` (config registration) or a method
explicitly selects it.

## Attention mechanics

For a decode step, image mass is the attention assigned to the image-token
columns. Both interventions operate per head and renormalize:

- **floor**: if `mass < tau`, scale image weights so the new mass is `tau`,
  distributing the removed mass over the non-image columns;
- **amplify**: multiply image weights by `alpha`.

`attention_probe` instead replays a stored continuation token by token and
records image mass at the traced layers (default 18-21).

## Analyses

| name | tables |
|---|---|
| `visualswap` | base/probe/delta per subset, exp2 sanity, inertia consistency, multi-turn recovery |
| `diag` | accuracy, McNemar p, trunc rate, shallow/mid/deep attention breakdown, PNG plots & Hub pack |
| `savp` | extends `diag` with `savp_metrics_table.md` (`<=1.20x` latency check, early-stop, pool, reset, sink, APCD) |

`scipy` is optional; the exact binomial test has a pure-Python fallback and
t-tests fall back to a normal approximation.

## Tests

```bash
python -m pytest -q
```

The CPU test suite covers config merging/validation, record schemas, scoring,
parsers, registries and summary tables. GPU model runs are not part of CI.

## Provenance

Prompt layouts, token ids, layer indices and scoring rules mirror the original
`../visualswap_experiments` bundle. Data/model binaries and generated
`*.jsonl`/`*.log` are git-ignored.
