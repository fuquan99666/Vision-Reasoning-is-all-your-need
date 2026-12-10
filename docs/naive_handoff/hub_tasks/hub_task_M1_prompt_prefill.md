## 背景与假设

在单向因果注意力架构中，默认的 `[Image] -> [Question]` 排版使图像 token 在 prefill 阶段无法关注问题文本，且问题文本夹在图像与 `<think>` 之间拉大了相对距离；同时 L5 已证实视觉注意力集中在生成最初 20 步。本实验零成本验证：
1. 将输入反转为 **`[Question] -> [Image]`**（`q_before_img`）；
2. 在 `<think>\n` 开头做视觉信息 Prefill 总结引导（`visual_prefill`）；
3. 两者组合（`q_before_img_prefill`），相比标准 `baseline` 能否显著提升感知与空间任务准确率。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/naive-solutions`
- **方法与配置**：`naive_prompt` + `configs/naive/m1_prompt_prefill.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **推荐基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)（可替换同类基准并注明）
- **详细操作手册**：`docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

```bash
# 1. 冒烟验证
python -m vreason run naive_prompt --model Qwen3-VL-8B-Thinking \
  --output results/smoke_m1 --gpu 0 \
  --config configs/naive/m1_prompt_prefill.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_m1 --plots

# 2. 30 题 Pilot 定标（续跑零浪费）
python -m vreason run naive_prompt --model Qwen3-VL-8B-Thinking \
  --output results/naive_m1_vstar --gpu 0 \
  --config configs/naive/m1_prompt_prefill.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/naive_m1_vstar --plots

# 3. 正式全量（V*Bench / HRBench-8K / MathVista_MINI）
python -m vreason run naive_prompt --model Qwen3-VL-8B-Thinking \
  --output results/naive_m1_vstar --gpu 0 \
  --config configs/naive/m1_prompt_prefill.json --set runtime.resume=true
python -m vreason summarize diag --root results/naive_m1_vstar --plots
```

## 验收标准与防截断提醒
1. **防截断（重要）**：默认 `generation.max_new_tokens=8192`（简单题遇 EOS 自动早停），**禁止调小**；跑实验过程中截断长度可直接提高至当前限制的 2 倍即 **`16384`**（`--set generation.max_new_tokens=16384`），避免长思考被误截断；
2. `summary_table.md` 中 `Attention partition normalization check: PASS` 且 `Trunc (%) < 10%`；
3. 核查 `cases_review.md` 中 `q_before_img_prefill` 确实在 `[PREFILL]` 后顺着提取视觉要点并规范输出最终答案；
4. 上传 `report/hub_upload/`（`< 10 MiB`）至 Hub。
