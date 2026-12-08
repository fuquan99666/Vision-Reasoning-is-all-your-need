## 背景与诊断假设

在 `Qwen3-VL-8B-Thinking` 上，此前实验已观察到其在高分辨率/细粒度感知任务上弱于 Instruct，且在 VisualSwap 上存在严重文本惯性。本任务旨在通过**输入端破坏性诊断**回答两个核心问题：
1. **盲测与噪声鲁棒性（实验 2）**：把输入图片完全删除（`no_image`）或替换为等分辨率高斯噪声图（`gaussian_noise`），模型准确率会降到多少？更重要的是，**Thinking 模型能否在思维链中明确意识到图片缺失或全是噪声**，还是会凭语言先验强行编造视觉细节？
2. **随机遮挡 vs 关键区域遮挡（实验 3）**：使用 Qwen3-VL 自身问句条件注意力 Saliency 定位关键区域并遮挡 30%/50%（`saliency_mask_30/50`），并与同网格、同面积的随机遮挡（`random_mask_30/50`）和低显著性遮挡（`low_saliency_mask_30`）对照，观察模型对关键视觉证据缺失的敏感度与 CoT 反应。
3. **全程浅/中/深层注意力监控（实验 9）**：记录浅 `(2..5)` / 中 `(16..19)` / 深 `(30..33)` 层对图像、System、Question、CoT 的注意力占比及 2D 空间热力图还原。

## 执行模型与数据集

- **模型**：`Qwen3-VL-8B-Thinking`
- **基准（可自行修改，但尽量参照 `191 + 200 + 200` 配比）**：
  - 推荐默认参照：
    1. `V*Bench`（191 题全量，细粒度感知）
    2. `HRBench-8K`（200 题抽样，高分辨率感知）
    3. `MathVista_MINI`（200 题对照，视觉数学）
  - **允许自行调整**：实验组可根据服务器现成数据自行替换或增补其他评测集（通过 `--set diag.benchmark=tsv|jsonl diag.data_path=/path/to/file` 一键切换，无需改代码），但尽量参照上述 **`191 + 200 + 200`** 的规模与“感知 + 高分/空间 + 数学对照”配比来测，并在结果说明中注明实际使用的数据集与样本数。
- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/diagnostic-experiments`
- **详细操作与排错手册**：`docs/diag_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

### 1. 冒烟验证（必做，约 2 分钟）
```bash
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/smoke_diag_a --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_diag_a --plots
```

### 2. 小规模 Pilot 定标（实验组执行，算法组远程看图确认；复用断点零浪费）
> 由于算法组无 GPU，请先在首个基准前 30 题上跑 Pilot 并出图，发给算法组远程确认：
> - `report/figures/spatial_overlays/` 中 `saliency_mask_30` 是否准确遮挡了问题关键区域（若定位偏散，算法组将指示是否改用 `diag.saliency_method=edge`）；
> - `no_image` / `gaussian_noise` 的 `Trunc (%)` 与 `Issue-Aware (%)` 检出是否合理。
> 确认无需调参后，步骤 3 保持 `--set runtime.resume=true` 即可直接续跑剩余题目，前 30 题不重跑。

```bash
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_vstar --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/diag_a_vstar --plots
```

### 3. 正式全量运行（支持多卡分片 + `--set runtime.resume=true`）
```bash
# V*Bench 全量
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_vstar --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json --set runtime.resume=true

# HRBench-8K (200 题)
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_hrbench --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K dataset.max_samples=200 \
        diag.shuffle_samples=true runtime.resume=true

# MathVista_MINI (200 题；预设已含 max_new_tokens=8192 防截断)
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_mathvista --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200 \
        runtime.resume=true
```

### 4. 一键汇总与出图
```bash
python -m vreason summarize diag --root results/diag_a_vstar --plots
python -m vreason summarize diag --root results/diag_a_hrbench --plots
python -m vreason summarize diag --root results/diag_a_mathvista --plots
```

## 可调参数与防截断提醒
- **⚠️ 防截断（重要）**：`Qwen3-VL-8B-Thinking` 思维链较长（尤其是无图/噪声/遮挡时易反复怀疑），预设已统一设置 `generation.max_new_tokens=8192`（遇 EOS 会自动提前结束，不增加短题开销）。**请勿随意调小此上限**；若汇总表中基线 `Trunc (%) > 10%`，建议升至 `16384` 重测，避免出现大量被截断的无效答案。
- OOM 时优先调低 `generation.max_pixels=2097152`（或 `1048576`）或放宽 `diag.attn_every=64`。
- 遮挡填充方式默认 `diag.mask_fill=mean`；若需对比黑块/噪声块可传 `zero` / `gaussian`。
- 显著性默认 `diag.saliency_method=self_attn`；可在 MathVista 上抽测对比 `diag.saliency_method=edge`。

## 交付与验收标准
1. 检查 `report/summary_table.md` 中 `Attention partition normalization check: PASS`，并核查 `Trunc (%)` 未出现大面积截断。
2. 使用 `expctl.py upload` 将每个数据集 `report/hub_upload/` 下的 `< 10 MiB` 报告包（`summary.json`、`summary_table.md`、`cases_review.md` 及核心图）上传至本实验 `results/`。
3. 原始 `records*.jsonl` 与 `spatial_maps/*.npz` 保留在服务器 `shared-data/` 并在结果说明中注明路径。
