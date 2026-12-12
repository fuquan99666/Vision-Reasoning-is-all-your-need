## 背景与假设

Stage 1 先剥离所有外部检测与 KV 裁剪手术，仅保留自校准解码控制底座，验证“省算力 + 终答视觉锚定”的纯解码收益：
1. **自校准相对熵早停（Early-Stop + 反思预算 `B_ref = 2`）**：用样本内前 `warmup_tokens = 32` 步的中位数/MAD 自校准 $(\mu_0, \sigma_0)$，在段落末尾且无新视觉线索时，当近期平均熵 $\bar{H}_{\text{recent}} \le \max(\gamma_{\text{stop}} \cdot \mu_0,\; H_2(1/(1+\beta)))$ 时主动注入原生 `</think>\n` 收束思考。
2. **终答级视觉池对比核验（APCD）**：仅在 `</think>` 后输出答案核心 Token（前 32 步）时启用 `ReadOnlyCacheView` 盲态掩码对比解码（CVPR'24 标准参数 $\alpha = 0.5, \beta = 0.1$ + 无损单候选短路），额外耗时 `< 10 ms`。
3. 对比条件：`baseline`、`early_stop_only`、`apcd_only`、`stage1_ctrl`。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/stage1_decode_ctrl.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (160) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. 2 题冒烟验证
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/smoke_s1 --gpu 0 \
  --config configs/savp/stage1_decode_ctrl.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_s1 --plots

# 2. 30 题 Pilot 定标（加 resume 零浪费复用）
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
  --output results/s1_ctrl_vstar --gpu 0 \
  --config configs/savp/stage1_decode_ctrl.json \
  --set savp.calibration_file=$CALIB dataset.max_samples=30 runtime.resume=true
python -m vreason summarize savp --root results/s1_ctrl_vstar --plots

# 3. 4 卡并行全量（V*Bench 191 / HRBench-8K 160 / MathVista_MINI 200）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s1_ctrl_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage1_decode_ctrl.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s1_ctrl_vstar --plots

# 切换 HRBench-8K (160)：--set diag.benchmark=hrbench dataset.subset=HRBench8K diag.data_path=data/hrbench_splits/eval.tsv dataset.max_samples=160 diag.shuffle_samples=false savp.sample_offset=0
# 切换 MathVista_MINI (200)：--set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 直接提至 `16384` 并注明。
2. **Pass 门槛**：`MathVista_MINI` 掉点 `<= 1.0 pp`（无误杀数学推理），且 `V*Bench` / `HRBench` 因早停将 `Latency Ratio` 压低至 `<= 0.85x`，为 Stage 2–4 腾出时间预算。
3. 核查 `report/summary_table.md` 显示 `Attention partition normalization check: PASS`，并上传 `report/hub_upload/`（含 `savp_metrics_table.md`、`< 10 MiB`）至本实验 `results/`。
