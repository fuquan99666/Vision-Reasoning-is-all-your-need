## 背景与诊断假设

此前在 VisualSwap 上单次反思点 `reimage` 带来显著提升，但常规 CoT 推理中尚不清楚**定时/回看注入**究竟哪部分起了作用。本任务在同一套增量 KV-Cache 引擎（严格维护 Qwen3-VL 3D MRoPE 与 DeepStack 通道）下采用**双触发回看机制**：
- **规则**：思考过程中每生成 **`512` tokens** 触发一次回看注入（上限 4 次）；若思考在**未达到 512 tokens 时准备结束（输出 `</think>`）且此前从未触发过回看**，则在 `</think>` 进入 KV Cache 前将其拦截并触发一次兜底回看（`trigger="think_end_fallback"`），让模型在 `<think>` 内复核图像后再正常给出最终答案。

严格配对对比 6 组条件：
1. `baseline`：原始单轮 Thinking 推理；
2. `periodic_text`（实验 5）：在回看点注入 `"\nWait, let me check the image again.\n"`；
3. `periodic_vision`（实验 6）：在回看点注入缓存的原图 vision embedding + DeepStack 特征；
4. `periodic_vision_text`（实验 7）：在回看点注入 vision embedding + 反思文本（默认 `vision_first`）；
5. `periodic_random_gaussian`（实验 8 主对照）：在回看点注入**等长**且均值/方差与真实 vision embedding 严格匹配的连续高斯随机向量；
6. `periodic_random_tokens`（实验 8 辅对照）：在回看点注入**等长**的随机词表离散 token。

全条件同步执行浅/中/深层注意力采集（含每次回看前后 ±2 步强制采样，实验 9），并在所有可视化图中明确标出回看点（区分 `512t interval` 红虚线与 `pre-</think>` 紫点划线，且额外生成按 `Δstep = 0` 精确对齐的 `lookback_aligned_attention.png`）。

## 执行前注意（实验组 Pilot 定标 + 算法组远程确认）
> 由于算法组无 GPU，请实验组在全量放量前，先在首个基准（如 `V*Bench`）前 30 题上跑一次 Pilot 并生成 `report/`，发给算法组远程确认以下 3 项后再用 `runtime.resume=true` 续跑全量（前 30 题自动复用，零算力浪费）：
> 1. `summary_table.md` 中 `Lookbacks (int / pre-think)` 触发比例与 `lookback_aligned_attention.png` 是否清晰合理；
> 2. `cases_review.md` 中 `periodic_random_gaussian` 注入后模型输出是否仍正常可读（若出现崩溃乱码，算法组将指示把 `diag.random_embed_scale` 调降至 `0.5`）；
> 3. 确认是否需要额外加测一组小规模超参对照（如 `diag.inject_interval=256` 或 `diag.vision_text_order=text_first`）。

## 执行模型与数据集

- **模型**：`Qwen3-VL-8B-Thinking`
- **基准（可自行修改，但尽量参照 `191 + 200 + 200` 配比）**：
  - 推荐默认参照：`V*Bench`（191 全量）+ `HRBench-8K`（200 抽样）+ `MathVista_MINI`（200 对照）。
  - **允许自行调整**：实验组可根据服务器现成数据自行替换或增补其他评测集（使用 `--set diag.benchmark=tsv|jsonl diag.data_path=/path/to/file` 一键切换，无需改代码），但尽量参照 **`191 + 200 + 200`** 的规模与三类配比来测，并在结果说明中注明实际使用的数据集与样本数。
- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/diagnostic-experiments`
- **详细操作手册**：`docs/diag_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

### 1. 冒烟验证（必做，约 2 分钟）
```bash
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/smoke_diag_c --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_diag_c --plots
```

### 2. 小规模 Pilot 定标（实验组先跑 30 题出图 -> 算法组远程拍板）
```bash
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/diag_c_vstar --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/diag_c_vstar --plots
```

### 3. 正式全量运行（算法组确认参数后，建议 4 卡并行 + `resume=true` 复用前 30 题）
```bash
# V*Bench 全量（按需把 inject_interval 替换为算法组定标值）
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/diag_c_vstar --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json --set runtime.resume=true

# HRBench-8K (200 题)
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/diag_c_hrbench --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K dataset.max_samples=200 \
        diag.shuffle_samples=true runtime.resume=true

# MathVista_MINI (200 题；预设已含 max_new_tokens=8192 防截断)
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/diag_c_mathvista --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200 \
        runtime.resume=true
```

### 4. 一键汇总与出图
```bash
python -m vreason summarize diag --root results/diag_c_vstar --plots
python -m vreason summarize diag --root results/diag_c_hrbench --plots
python -m vreason summarize diag --root results/diag_c_mathvista --plots
```

## 可调参数与防截断提醒（按算法组后续消融需要）
- **⚠️ 防截断（重要）**：周期性注入会自然拉长思考过程，预设已统一设置 `generation.max_new_tokens=8192`（遇 EOS 会自动提前结束），**请勿随意调小此上限**；若汇总表中出现 `Trunc (%) > 10%`，建议进一步升至 `16384` 重测，避免大量答案被截断。
- `diag.inject_interval`：默认 **`512`**，可按需消融 `256 / 512 / 1024`
- `diag.inject_on_think_end_if_none`：默认 **`true`**（未满 512 tokens 即闭合 `</think>` 时拦截触发一次兜底回看）
- `diag.max_injections`：默认 `4`，可扫 `2 / 4 / 6`
- `diag.vision_text_order`：默认 `"vision_first"`，可消融 `"text_first"`
- `diag.random_embed_scale`：默认 `1.0`；`diag.random_embed_deepstack`：默认 `false`；`diag.random_embed_3d_pos`：默认 `false`

## 交付与验收标准
1. 检查 `report/summary_table.md` 中 `Attention partition normalization check: PASS`、`Lookbacks (int / pre-think)` 统计正常，并核查 `Trunc (%)` 未出现大面积截断。
2. 重点检查 `report/figures/lookback_aligned_attention.png`（Δstep=0 精确回看点对齐图）、`image_attention_by_condition.png`、`attention_region_evolution.png`（确认 512t 红虚线与 `pre-</think>` 紫点划线标注清晰）、`spatial_overlays/*.png`（核对回看前后帧）与 `cases_review.md`（查看带 `[LOOKBACK #...]` 标记的救回/伤害样例）。
3. 使用 `expctl.py upload` 上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`；大文件留存 `shared-data/`。
