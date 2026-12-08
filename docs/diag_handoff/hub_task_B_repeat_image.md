## 背景与诊断假设

如果长思维链性能退步源于“初始视觉 token 数量在长上下文中占比过低、容易被文本稀释”，那么在**输入端直接把同一张图重复 $K \in \{1, 2, 3, 5\}$ 次作为多份 vision embedding 输入**（实验 4），能否显著提升视觉注意力总量与准确率？同时，通过浅/中/深层分区注意力及**逐副本注意力统计（`image_orig_per_copy`）**（实验 9），我们可以检验模型究竟是均匀吸收了多份副本，还是存在强烈的位置偏置（如只看第一份或最后一份）。

## 执行模型与数据集

- **模型**：`Qwen3-VL-8B-Thinking`
- **基准（可自行修改，但尽量参照 `191 + 200 + 200` 配比）**：
  - 推荐默认参照：`V*Bench`（191 全量）+ `HRBench-8K`（200 抽样）+ `MathVista_MINI`（200 对照）。
  - **允许自行调整**：实验组可根据服务器现成数据自行替换或增补其他评测集（使用 `--set diag.benchmark=tsv|jsonl diag.data_path=/path/to/file` 一键切换，无需改代码），但尽量参照 **`191 + 200 + 200`** 的规模与三类配比来测，并在结果说明中注明实际使用的数据集与样本数。
- **测试条件**：`repeat_1`（基线）、`repeat_2`、`repeat_3`、`repeat_5`
- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/diagnostic-experiments`
- **详细操作手册**：`docs/diag_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

### 1. 冒烟验证（必做，约 2 分钟）
```bash
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/smoke_diag_b --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_diag_b --plots
```

### 2. 小规模 Pilot 定标（实验组执行，算法组远程确认；复用断点零浪费）
> 由于算法组无 GPU，请先在首个基准前 30 题上跑 Pilot 并出图，确认：
> - `repeat_5` 在当前显卡上以默认 `generation.max_pixels=2097152` 无 OOM（若 OOM 则统一下调为 `1048576` 并确保 1/2/3/5× 使用同一上限）；
> - `report/figures/repeat_copy_attention.png` 正常展示各副本注意力占比且 `Trunc (%)` 合理。
> 确认后步骤 3 保持 `--set runtime.resume=true` 即可续跑，前 30 题不重跑。

```bash
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/diag_b_vstar --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/diag_b_vstar --plots
```

### 3. 正式全量运行
```bash
# V*Bench 全量
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/diag_b_vstar --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json --set runtime.resume=true

# HRBench-8K (200 题，注意 repeat_5 会使视觉 token 翻 5 倍，默认已设 max_pixels=2097152)
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/diag_b_hrbench --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K dataset.max_samples=200 \
        diag.shuffle_samples=true runtime.resume=true

# MathVista_MINI (200 题；预设已含 max_new_tokens=8192 防截断)
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/diag_b_mathvista --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200 \
        runtime.resume=true
```

### 4. 一键汇总与出图（含专属 `repeat_copy_attention.png`）
```bash
python -m vreason summarize diag --root results/diag_b_vstar --plots
python -m vreason summarize diag --root results/diag_b_hrbench --plots
python -m vreason summarize diag --root results/diag_b_mathvista --plots
```

## 可调参数与防截断提醒
- **⚠️ 防截断（重要）**：预设已统一设置 `generation.max_new_tokens=8192`（遇 EOS 会自动提前结束），**请勿随意调小此上限**以免 Thinking 答案被频繁截断；若汇总表中基线 `Trunc (%) > 10%`，建议进一步放宽至 `16384`。
- 若 `repeat_5` 在高分辨率图上 OOM，优先下调 `--set generation.max_pixels=1048576`（并确保 `repeat_1/2/3/5` 在同一次运行中使用完全相同的 `max_pixels` 以保证公平对照！）。
- 如需追加更多重复次数，可覆盖 `--set 'diag.repeat_counts=[1,2,3,5,8]'`。

## 交付与验收标准
1. 检查 `report/summary_table.md` 中 `Attention partition normalization check: PASS`，并核查 `Trunc (%)` 未出现大面积截断。
2. 确认 `report/figures/repeat_copy_attention.png` 正常展示 Copy 1..K 在浅/中/深层的注意力分布。
3. 使用 `expctl.py upload` 上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`；大文件留存 `shared-data/`。
