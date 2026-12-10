## 背景与假设

Stage 4 在 Stage 3 闭环上接入底层 KV 机制优化，并在冻结超参下完成全消融与 `Qwen3-VL-8B-Instruct` 对照（H5）：
1. **避开 `k_norm` 陷阱的 Value-Norm MAD Visual Sink 净化**：`Qwen3-VL` 对 Key 施加了 `k_norm` 抹平模长，因此改在中层（`L16–23`）读取无归一化的 Value L2 范数 `||V||_2`，结合低外部显著性门控与稳健 MAD 离群准则识别背景冗余 Sink（全程保护索引 `0` 的 `<BOS>`）。
2. **零 KV 膨胀 3D M-RoPE 同态重锚 vs PRCR 追加**：在“触发回看但无新 Crop 入池”分支，对比 `stage4_full`（利用 RoPE 群同态在 fp32 下对原图及已入池 Crop 的 Key 施加标量 3D 偏移 $(\Delta, \Delta, \Delta)$ 原地平移，零新增 KV 且严格保持稀疏网格 2D 几何）与 `stage4_prcr_append`（末尾重追加全局视觉块）。
3. **全四阶段消融 & H5 跨任务无害性检验**：同一配置同步跑完 `baseline`、`stage1_ctrl`、`stage2_static`、`stage3_full`、`stage4_full`、`stage4_prcr_append`，并与 `Qwen3-VL-8B-Instruct` 对照验证“感知追平/反超 Instruct + 数学保持 Thinking 优势 + 耗时倍率 `<= 1.20x`”。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/stage4_full_ablation.json`
- **模型**：`Qwen3-VL-8B-Thinking`（及 `Qwen3-VL-8B-Instruct` 基线对照）+ `grounding-dino-tiny` + `siglip2-base-patch16-384`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. 2 题冒烟验证（含离线 grid 与真实外部模型）
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/smoke_s4 --gpu 0 \
  --config configs/savp/stage4_full_ablation.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_s4 --plots

# 2. 4 卡并行完整消融（V*Bench 191 / HRBench-8K 200 / MathVista_MINI 200）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s4_full_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage4_full_ablation.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s4_full_vstar --plots

# 3. 同底座 Instruct 参考基线（H5 对照）
python -m vreason run savp_cot --model Qwen3-VL-8B-Instruct \
  --output results/h5_instruct_vstar --gpu 0 \
  --config configs/savp/stage1_decode_ctrl.json \
  --set 'savp.conditions=["baseline"]' runtime.resume=true
python -m vreason summarize savp --root results/h5_instruct_vstar
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 升至 `16384`。
2. **核心看板验收**：核查 `savp_metrics_table.md` 中 `stage4_full` 的 `Lat Ratio <= 1.20x`（`PASS`），对比 `stage4_full` vs `stage4_prcr_append` 的延迟与精度权衡，及 `Sink (%)`、`Reanchors`、`McNemar p` 与 `Rescue / Harm`。
3. 核查 `Attention partition normalization check: PASS`，将三基准 `report/hub_upload/`（`< 10 MiB`）上传至本实验 `results/`。
