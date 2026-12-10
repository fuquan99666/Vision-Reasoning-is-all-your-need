## 背景与假设

本实验是**反启发式立论套件（H2）**，专门回应“Trigger Gate 是否靠人工凑反思词表，或者只要中途打断思考就能涨点”的审稿质疑。固定视觉池（`gdino_siglip`）、句末原子重置与终答 APCD 完全一致，仅切换 6 种触发策略：
1. `trig_never`：从不在 Mid-CoT 触发（纯静态池对照）；
2. `trig_periodic_512`：每 512 tokens 机械盲触发；
3. `trig_adaptive`：完整自适应触发（Z-score 尖峰 + 反思词 + 句末视觉线索）；
4. `trig_random_matched`：**逐样本严格等预算随机触发**（读取同题 `trig_adaptive` 实际触发次数，在随机句末触发完全相同的次数）；
5. `trig_entropy_only`：**彻底删除所有人工反思/视觉关键词词表**，仅凭无监督信息熵尖峰 $z_t > z_{\text{trig}}$ 触发；
6. `trig_keyword_only`：仅凭关键词触发（不使用熵尖峰）。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/exp_h2_trigger_gate.json`
- **模型**：`Qwen3-VL-8B-Thinking` + `grounding-dino-tiny` + `siglip2-base-patch16-384`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. 2 题冒烟验证
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/smoke_h2 --gpu 0 \
  --config configs/savp/exp_h2_trigger_gate.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_h2 --plots

# 2. 4 卡并行全量（注意 trig_adaptive 排在 trig_random_matched 前以确保同题预算配对）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h2_trig_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/exp_h2_trigger_gate.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/h2_trig_vstar --plots
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 升至 `16384`。
2. **核心证伪判据**：
   - 检查 `savp_metrics_table.md` 中 `trig_adaptive` 与 `trig_random_matched` 的 `Triggers` 均值基本一致，且 `trig_adaptive` 在 `Acc` 上显著优于 `trig_random_matched` 与 `trig_periodic_512`（`McNemar p < 0.05`）；
   - 验证纯信息论 `trig_entropy_only`（零人工词表）保留绝大部分增益，证明触发机制非词表拼凑。
3. 上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`。
