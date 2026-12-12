## 背景与假设

Stage 3 在静态池之上开启 **Mid-CoT 被动监听动态扩池与分流 Context Reset**，拆为 `3a -> 3b` 双条件对比隔离风险：
1. 在 `<think>` 解码中，由自校准 Z-score 尖峰（$z_t > z_{\text{trig}}$）、原生反思词或句末视觉线索唤醒外部显著性检测（纯数学句经短语清洗返回空列表，直接静默放行）。
2. 新 Crop 通过 `WriteGate` 后，走 `Qwen3-VL` ViT + DeepStack 因果增量 Chunk Prefill（禁止孤立抽 KV 拼块），完整保留 DeepStack 特征与因果 KV。
3. **分流对比**：
   - `stage3a_dyn_noreset`：只增量挂载新 Crop，不回滚旧 CoT；
   - `stage3_full`（`3b`）：当有新高分 Crop 入池时，原子回滚 `(past_kv, span_tracker, cur_rope, generated_ids)` 至上一个熵平稳的句末 `AnchorCheckpoint`，物理清除摇摆错链；无新 Crop 时保留完整推导链。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/stage3_dynamic_pool.json`
- **模型**：`Qwen3-VL-8B-Thinking` + `grounding-dino-tiny` + `siglip2-base-patch16-384`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (160) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. 2 题冒烟验证
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/smoke_s3 --gpu 0 \
  --config configs/savp/stage3_dynamic_pool.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_s3 --plots

# 2. 30 题 Pilot 定标
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/s3_dyn_vstar --gpu 0 \
  --config configs/savp/stage3_dynamic_pool.json \
  --set savp.calibration_file=$CALIB dataset.max_samples=30 runtime.resume=true
python -m vreason summarize savp --root results/s3_dyn_vstar --plots

# 3. 4 卡并行全量（V*Bench 191 / HRBench-8K 160 / MathVista_MINI 200）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s3_dyn_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage3_dynamic_pool.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s3_dyn_vstar --plots
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 升至 `16384`。
2. **结构不变量验收**：全程零 `AssertionError`（`cache_seq_len == span_tracker.total_len` 且 `Attention partition normalization check: PASS`），`cases_review.md` 可见 `[SAVP MOUNT ... pruned=N]` 截断错链并修正推理。
3. **Pass 门槛**：`stage3_full` 三基准综合 Acc 优于 `stage2_static`，且 `Latency Ratio <= 1.20x`；上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`。
