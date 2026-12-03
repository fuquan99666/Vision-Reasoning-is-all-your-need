# VisualSwap core algorithm

Inference-time code for the VisualSwap experiments: the image-swap protocol,
the prompt-based re-examination interventions, the attention instrumentation,
and the scoring/summary used to produce the paper tables. There is **no
training stage**; everything runs at inference.

The extraction keeps only the algorithm. Experiment harnesses (bash scripts,
per-run JSON configs, extra model/benchmark adapters) were intentionally
dropped. Two Qwen3-VL checkpoints are wired in as illustrative targets:
`Qwen3-VL-8B-Instruct` and `Qwen3-VL-8B-Thinking`.

## Protocol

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

## Layout

```
Code/
  data/  models/  results/        artifact roots (placeholders, see READMEs)
  src/visualswap/
    cli.py                        python -m visualswap {list,check,run,summarize,rescore}
    config.py                     typed ExperimentConfig / SummaryConfig + dotted --set
    paths.py                      VISUALSWAP_ROOT-relative paths
    backends/
      spec.py                     ModelSpec (Qwen3-VL defaults)
      hf.py                       processor/model loading, input building
      vllm.py                     vLLM engine + chunked generation
      qwen_attention.py           eager attention hooks, floor/amplify forwards
    data/
      visualswap.py               VS-Bench parquet + original TSV -> sample dicts
      prompts.py                  exp1-exp4 prompt layouts
      records.py                  validated StageRecord replay of saved generations
    scoring/
      parsers.py                  letters, numbers, options
      visualswap.py               exp1/exp2/exp3 scoring
    methods/                      six runnable experiments
    analysis/                     visualswap summary + stats
    tools/rescore.py              offline re-scoring with corrected metadata
```

## Install

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

For tests and summaries only, `pip install -e .` plus `pip install pytest` is
enough; torch/vLLM are imported lazily.

## Artifacts

Set `VISUALSWAP_ROOT` to relocate `data/`, `models/` and `results/` without
editing code. See [data/README.md](data/README.md) and
[models/README.md](models/README.md).

```bash
python -m visualswap check      # paths + optional dependency probe
```

## Quick start

```bash
python -m visualswap list

# main protocol (resumable)
python -m visualswap run visualswap \
  --model Qwen3-VL-8B-Instruct \
  --output results/visualswap/Qwen3-VL-8B-Instruct \
  --gpu 0 --set dataset.subset=MathVista_MINI

# mechanism runs read the saved generations
python -m visualswap run attention_probe --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_attention/Qwen3-VL-8B-Thinking.jsonl \
  --set dataset.subset=MathVista_MINI attention_probe.mode=main

python -m visualswap run reimage --model Qwen3-VL-8B-Instruct \
  --output results/visualswap_reimage/Qwen3-VL-8B-Instruct.jsonl

# tables without a GPU
python -m visualswap summarize visualswap --root results/visualswap
```

## Configuration

All runtime defaults live in one typed `ExperimentConfig` in
`src/visualswap/config.py`, grouped into sections (`dataset`, `model`,
`runtime`, `generation`, `protocol`, `context_ablation`, `attention_probe`,
`attention_floor`, `attention_amplify`, `reimage`). Methods read
`ctx.cfg.attention_floor.tau` instead of scattered dictionary lookups.

A JSON file or `--set` override uses the same dotted paths; unknown keys and
wrong types fail before any model is loaded:

```json
{
  "dataset": {"subset": "MathVision", "max_samples": 100},
  "generation": {"chunk_size": 8, "temperature": 0.0},
  "attention_floor": {"tau": 0.08, "conditions": ["probe", "probe_floor_all"]}
}
```

```bash
python -m visualswap run attention_floor --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_floor/Qwen3-VL-8B-Thinking.jsonl \
  --config my_run.json --set generation.probe_max_new_tokens=256

# list values use JSON syntax; quote the whole override in the shell
python -m visualswap run attention_floor --model Qwen3-VL-8B-Thinking \
  --output results/visualswap_floor/Qwen3-VL-8B-Thinking.jsonl \
  --set 'attention_floor.conditions=["probe","probe_floor_mid"]'
```

Saved generations consumed by the mechanism methods and summaries are
validated into `StageRecord` (`id`, `output`, `score`, `pred`, plus preserved
extra fields) when they are loaded. A malformed line or changed field type
reports `path:line` immediately, before the model is loaded. Resuming the main
protocol ignores one truncated final line (no trailing newline), since a killed
writer leaves it behind; all complete lines are still validated.

## Methods

| name | what it runs | output |
|---|---|---|
| `visualswap` | exp1-exp4 over vLLM | `<out>/<subset>_exp{1..4}.jsonl` |
| `context_ablation` | probe with 0/25/50/75/100% of `R_a` | one JSONL, `ratio` column |
| `attention_probe` | teacher-forced image-attention trace (main / context) | `<model>_main.jsonl` etc. |
| `reimage` | re-append `I_b` before/after `P` or in a new user turn | `<model>.jsonl` |
| `attention_floor` | per-head image-attention floor during decoding | `<model>_full.jsonl` |
| `attention_amplify` | multiply image attention by `alpha` | `<model>_full.jsonl` |

The three attention/re-append methods hook Qwen's eager attention path.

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

`scipy` is optional; the exact binomial test has a pure-Python fallback and
t-tests fall back to a normal approximation.

## Adding a method

Registries are lazy, so a new method is one file plus one map line:

```python
# src/visualswap/methods/my_probe.py
from ..utils.registry import register_method
from .base import BaseMethod, RunContext

@register_method("my_probe")
class MyProbe(BaseMethod):
    def run(self, ctx: RunContext) -> None:
        ctx.set_gpu()
        cfg = ctx.cfg
        # ctx.output, ctx.spec, ctx.shard(...), ctx.done_keys(...), ctx.open_output(...)
```

Add `"my_probe": "my_probe"` to `METHOD_MODULES`, and add a frozen dataclass
section to `ExperimentConfig` for its options. Keep heavy imports (torch, vLLM,
pyarrow) inside `run` so `list` stays import-light.

## Provenance

Prompt layouts, token ids, layer indices and scoring rules mirror the original
`../visualswap_experiments` bundle. Data/model binaries and generated
`*.jsonl`/`*.log` are git-ignored.
