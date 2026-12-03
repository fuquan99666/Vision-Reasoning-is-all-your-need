# Models

Each entry is a local Hugging Face directory. `--model` accepts a name under
this folder or an absolute path. Only two checkpoints are wired in:

```
models/
  Qwen3-VL-8B-Instruct/
  Qwen3-VL-8B-Thinking/
```

Qwen3-VL token ids, trace layers and the thinking marker are `ModelConfig`
fields in `src/visualswap/config.py`; `src/visualswap/backends/spec.py` resolves
them into `ctx.spec`, which every method reads.

## Download

No weights are committed. From the repository root, with `huggingface_hub`
installed (`requirements.txt` pins it):

```bash
hf download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir models/Qwen3-VL-8B-Instruct
hf download Qwen/Qwen3-VL-8B-Thinking \
  --local-dir models/Qwen3-VL-8B-Thinking
```

Each checkpoint is about 17 GB in bf16 (about 34 GB for both). In mainland
China you can set `HF_ENDPOINT=https://hf-mirror.com` first. The older
`huggingface-cli download ...` command is equivalent.

Keep `Instruct` / `Thinking` in the directory names: `attention_floor` picks a
default re-image condition from `ctx.model_name`.

To use a different checkpoint, pass `--model /absolute/path` and override the
matching `model.*` options:

```bash
python -m visualswap run visualswap --model /data/Qwen3-VL-8B-Instruct \
  --output results/my_run \
  --set model.image_token_id=151655 model.trace_layers=[18,19,20,21]
```

`models/*` is gitignored; weights are never committed. If the model tree lives
elsewhere, point `VISUALSWAP_ROOT` at a directory containing `models/`, `data/`
and `results/`.
