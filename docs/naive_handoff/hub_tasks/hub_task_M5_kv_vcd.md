## 背景与假设

L3 表明 Thinking 模型的旧 CoT 语言惯性高达 85.6%–90.6%，而 L7 暴露出中间层注意力干预跨模型泛化不稳定。本实验直接在模型无关的 **Logits 层**做免训练视觉对比解码：
- 复用当前已生成的完整 KV Cache（经 `ReadOnlyCacheView` 零拷贝、零写脏），仅将 `image_orig` 列在 `attention_mask` 中屏蔽，跑 1 步盲态前向得到保留完整 CoT 的纯文本先验分布 $z_{\text{blind}}$；
- 按 $z_{\text{guided}} = 1.5\,z_{\text{full}} - 0.5\,z_{\text{blind}}$（$\alpha = 0.5$）抵消长 CoT 文本惯性，并配标准 Adaptive Plausibility Constraint 安全阀（$\beta = 0.1$）与数学无损单候选短路加速（$\max p_{\text{full}} > 0.9091$ 时自动跳过盲态前向）。
- 对比条件：`baseline` vs `vcd_always`。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/naive-solutions`
- **方法与配置**：`naive_vcd` + `configs/naive/m5_kv_vcd.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **推荐基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

```bash
# 1. 冒烟验证
python -m vreason run naive_vcd --model Qwen3-VL-8B-Thinking \
  --output results/smoke_m5 --gpu 0 \
  --config configs/naive/m5_kv_vcd.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_m5 --plots

# 2. 30 题 Pilot 定标
python -m vreason run naive_vcd --model Qwen3-VL-8B-Thinking \
  --output results/naive_m5_vstar --gpu 0 \
  --config configs/naive/m5_kv_vcd.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/naive_m5_vstar --plots

# 3. 正式全量
python -m vreason run naive_vcd --model Qwen3-VL-8B-Thinking \
  --output results/naive_m5_vstar --gpu 0 \
  --config configs/naive/m5_kv_vcd.json --set runtime.resume=true
python -m vreason summarize diag --root results/naive_m5_vstar --plots
```

## 验收标准与防截断提醒
1. **防截断（重要）**：默认 `generation.max_new_tokens=8192`（遇 EOS 自动早停），**禁止调小**；跑实验过程中截断长度可直接提高至当前限制的 2 倍即 **`16384`**（`--set generation.max_new_tokens=16384`），避免长链答案被截断；
2. 核查 `records.jsonl` 中 `vcd_applied_frac`、`vcd_skipped_singleton_steps`、`vcd_flip_argmax_steps` 及平均耗时；
3. `summary_table.md` 中 `Attention partition normalization check: PASS`；
4. 上传 `report/hub_upload/`（`< 10 MiB`）至 Hub。
