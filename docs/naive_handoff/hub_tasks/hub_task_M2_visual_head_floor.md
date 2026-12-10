## 背景与假设

既有 L6/L7 对监控层内所有 head 统一施加固定常数注意力下限 $\tau$，导致非视觉语言头被注入噪声（Kimi 上单 Floor 掉点 −4.1 pp）。而简单按前 4 步原始注意力质量选头又易受低 Value 模长 Attention Sink 污染。本实验在**反转输入顺序（`[Question] -> [Image]`）**下，仅在中/深层（L8–35）验证两种去 Sink 视觉头筛选机制（Top-30% 头 + 相对下限 $\gamma = 0.5$ + 最大缩放护栏 `4.0`）：
1. `baseline`：反转输入顺序，不施加下限保护（严格配对对照）；
2. `causal_delta`：step 0 跑 1 步共享 KV 遮图前向，按头输出向量的相对因果变化选 Top-30% 视觉头；
3. `value_norm`：零额外前向，跳过前 4 步模板词，按 step 4–11 视觉 Value 分量范数占比中位数选 Top-30% 视觉头。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/naive-solutions`
- **方法与配置**：`naive_head_floor` + `configs/naive/m2_visual_head_floor.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **推荐基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

```bash
# 1. 冒烟验证
python -m vreason run naive_head_floor --model Qwen3-VL-8B-Thinking \
  --output results/smoke_m2 --gpu 0 \
  --config configs/naive/m2_visual_head_floor.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_m2 --plots

# 2. 30 题 Pilot 定标
python -m vreason run naive_head_floor --model Qwen3-VL-8B-Thinking \
  --output results/naive_m2_vstar --gpu 0 \
  --config configs/naive/m2_visual_head_floor.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/naive_m2_vstar --plots

# 3. 正式全量
python -m vreason run naive_head_floor --model Qwen3-VL-8B-Thinking \
  --output results/naive_m2_vstar --gpu 0 \
  --config configs/naive/m2_visual_head_floor.json --set runtime.resume=true
python -m vreason summarize diag --root results/naive_m2_vstar --plots
```

## 验收标准与防截断提醒
1. **防截断（重要）**：默认 `generation.max_new_tokens=8192`（遇 EOS 自动早停），**禁止调小**；跑实验过程中截断长度可直接提高至当前限制的 2 倍即 **`16384`**（`--set generation.max_new_tokens=16384`），防止长链截断混入误差；
2. 核查 `records.jsonl` 中 `head_calibrated == true`、`head_selected_count` 约占候选头 30% 及 `head_floor_triggered_frac` 合理；
3. `summary_table.md` 中 `Attention partition normalization check: PASS`；
4. 上传 `report/hub_upload/`（`< 10 MiB`）至 Hub。
