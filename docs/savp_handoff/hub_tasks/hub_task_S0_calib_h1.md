## 背景与假设

> **HRBench 更新** 首次运行请在仓库根目录执行 `python -m vreason.diagnostics.hrbench`。在 `data/hrbench_splits/` 中使用 `dev.tsv` 40 题校准，`pilot10.tsv` 和 `pilot30.tsv` 是其子集。冻结参数后仅用 `eval.tsv` 160 题评测。显式设置 `diag.data_path`，保持 `savp.sample_offset=0`。下文偏移 200 的校准方法仅适用于 MathVista。

在把 SAVP-CoT 全流程合入 VLM 解码前，首先完成两个零耦合前置定标动作：
1. **Stage 0A（外部显著性独立体检）**：在不加载 `Qwen3-VL-8B-Thinking` 的前提下，独立测试 `IDEA-Research/grounding-dino-tiny` + `google/siglip2-base-patch16-384` 在 `V*Bench`、`HRBench-8K`、`MathVista_MINI` 各 30 题上的短语清洗、检测框与 10% Padding 裁块质量及延迟（目标 `p50 < 100 ms`），彻底隔离检测器与 VLM 引擎 Debug。
2. **Stage 0B / H1（零重叠校准切片 ROC 定标）**：在与评测集 `[0:200)` **完全零重叠** 的切片 `[200:260)`（`savp.sample_offset=200`）上跑原生 `Thinking` 与 `Instruct` 基线，识别 `Instruct✓ Thinking✗`（过长 CoT 受害题）与 `Instruct✗ Thinking✓`（长链受益题），由 **Youden's $J$** 自动拟合 `z_trig` 与 `gamma_stop` 并导出冻结文件 `calibration_params.json`，从根本上杜绝“看测试集拍脑袋调阈值”。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_calib` + `configs/savp/stage0_saliency_check.json`、`savp_cot` + `configs/savp/stage0_calib_split.json`
- **模型**：`IDEA-Research/grounding-dino-tiny`、`google/siglip2-base-patch16-384`、`Qwen3-VL-8B-Thinking`、`Qwen3-VL-8B-Instruct`
- **数据集**：`V*Bench` (30 体检)、`HRBench-8K` (`pilot30.tsv` 体检 + `dev.tsv` 校准)、`MathVista_MINI` (`[0:30)` 体检 + `[200:260)` 校准)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
# 0. 环境与单测自检
python -m vreason check
python -m vreason list
python -m pytest tests/test_savp.py -v

# 1. Stage 0A：外部显著性三基准独立画框体检（不加载 Qwen3-VL）
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_vstar --gpu 0 \
  --config configs/savp/stage0_saliency_check.json
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_hrbench --gpu 0 \
  --config configs/savp/stage0_saliency_check.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K diag.data_path=data/hrbench_splits/pilot30.tsv diag.shuffle_samples=false
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_mathvista --gpu 0 \
  --config configs/savp/stage0_saliency_check.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI

# 2. Stage 0B / H1：在 [200:260) 无重叠校准切片上跑 Thinking & Instruct 基线并拟合冻结参数
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking --output results/s0_calib_think_mv --gpu 0 \
  --config configs/savp/stage0_calib_split.json --set runtime.resume=true
python -m vreason run savp_cot --model Qwen3-VL-8B-Instruct --output results/s0_calib_inst_mv --gpu 0 \
  --config configs/savp/stage0_calib_split.json --set runtime.resume=true

python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_h1_fit --gpu 0 \
  --set savp.calib_mode=fit_thresholds \
        savp.calib_thinking_records=results/s0_calib_think_mv \
        savp.calib_instruct_records=results/s0_calib_inst_mv
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：`stage0_calib_split.json` 默认 `max_new_tokens=8192`，若基线 `Trunc (%) > 10%` 立即追加 `--set generation.max_new_tokens=16384`。
2. 抽查 `results/s0_sal_*/saliency_previews/*.png` 与 `saliency_check_summary.md`：确认自然图目标框准确、数学题不乱出全图废框（`mean_admitted_area_ratio <= 0.45`）且单次检测 `latency_ms_p50 < 100 ms`。
3. 检查并上传 `results/s0_h1_fit/calibration_params.json` 与 `calibration_report.md` 至本实验 `results/`，后续 Stage 1–4 统一通过 `savp.calibration_file` 冻结引用。
