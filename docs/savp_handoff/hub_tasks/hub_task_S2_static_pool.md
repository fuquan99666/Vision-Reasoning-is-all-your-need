## 背景与假设

Stage 2 在 Stage 1 解码控制基础上引入模块 1 与模块 2 的 **Pre-CoT 静态局部视觉池**（零中途 KV 手术）：
1. 开局使用原问题 $Q$ 经 `extract_visual_subqueries` 清洗后驱动 `grounding-dino-tiny`（+ `siglip2-base-patch16-384` 兜底），通过 `WriteGate`（面积 `[0.01, 0.70]`、置信度门控、`IoU < 0.6` 去重、`max_slots = 3`）从高清原图裁出 `10%` Padding 高分辨率局部 Crop。
2. 将 `[orig_image, crop_1, ..., crop_k]` 直接交由 `Qwen3-VL` 官方多图 Prefill 接口一次性编码（自动获得原生 3D M-RoPE 与 DeepStack），终答 APCD 屏蔽全部原图与 Crop 视觉列。
3. 对比条件：`baseline`、`stage1_ctrl`、`stage2_static`。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/stage2_static_pool.json`
- **模型**：`Qwen3-VL-8B-Thinking` + `grounding-dino-tiny` + `siglip2-base-patch16-384`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. 2 题冒烟验证
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/smoke_s2 --gpu 0 \
  --config configs/savp/stage2_static_pool.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_s2 --plots

# 2. 30 题 Pilot 定标
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/s2_static_vstar --gpu 0 \
  --config configs/savp/stage2_static_pool.json \
  --set savp.calibration_file=$CALIB dataset.max_samples=30 runtime.resume=true
python -m vreason summarize savp --root results/s2_static_vstar --plots

# 3. 4 卡并行全量（V*Bench 191 / HRBench-8K 200 / MathVista_MINI 200）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s2_static_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage2_static_pool.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s2_static_vstar --plots
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 升至 `16384`。
2. **Pass 门槛**：`V*Bench` 与 `HRBench-8K` 准确率显著超越 `baseline` 与 `stage1_ctrl`，抽查 `pool_crops/*.png` 确认裁块清晰，且 `Latency Ratio <= 1.15x`。
3. 核查 `Attention partition normalization check: PASS`，上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`。
