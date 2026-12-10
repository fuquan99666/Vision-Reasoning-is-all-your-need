## 背景与假设

长 CoT 使 `q_cot` 与 `k_img` 的 MRoPE 相对距离持续拉大，触发远程位置衰减；而 `reimage` 虽能拉近距离，但重复塞入视觉 token 导致耗时翻倍与显存暴涨。本实验零新增 KV token，验证两类 MRoPE 位置干预：
1. `baseline`：标准每步 `+1` 推进；
2. `scale_all_025`（4A 全轴）：`<think>` 阶段 $T/H/W$ 三轴等比分数步长 $+0.25$；
3. `scale_t_025`（4A 仅 $T$ 轴）：`<think>` 阶段仅时间轴 $T$ 慢推进 $+0.25$，空间轴 $H/W$ 保持 $+1.0$；
4. `refresh_img_256`（4B 原地刷新）：每 `256` 个 `<think>` token（以及未满 256 步闭合 `</think>` 时加 1 次 `pre-</think>` 兜底）将缓存中 `image_orig` 对应的 Key 原地旋转平移至 `cur_rope - grid_span - 16`，保持图像内部 2D $(h,w)$ 相对几何不变。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/naive-solutions`
- **方法与配置**：`naive_mrope` + `configs/naive/m4_mrope_control.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **推荐基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

```bash
# 1. 冒烟验证（smoke 模式自动用 N=16 验证 4B 原地刷新路径）
python -m vreason run naive_mrope --model Qwen3-VL-8B-Thinking \
  --output results/smoke_m4 --gpu 0 \
  --config configs/naive/m4_mrope_control.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_m4 --plots

# 2. 30 题 Pilot 定标
python -m vreason run naive_mrope --model Qwen3-VL-8B-Thinking \
  --output results/naive_m4_vstar --gpu 0 \
  --config configs/naive/m4_mrope_control.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/naive_m4_vstar --plots

# 3. 正式全量
python -m vreason run naive_mrope --model Qwen3-VL-8B-Thinking \
  --output results/naive_m4_vstar --gpu 0 \
  --config configs/naive/m4_mrope_control.json --set runtime.resume=true
python -m vreason summarize diag --root results/naive_m4_vstar --plots
```

## 验收标准与防截断提醒
1. **防截断（重要）**：默认 `generation.max_new_tokens=8192`（遇 EOS 自动早停），**禁止调小**；跑实验过程中截断长度可直接提高至当前限制的 2 倍即 **`16384`**（`--set generation.max_new_tokens=16384`），避免长思维链截断；
2. 核查 `cases_review.md` 中 `scale_all_025` / `scale_t_025` 输出流畅可读，且 `refresh_img_256` 的 `lookback_aligned_attention.png` 与 `Lookbacks (int / pre-think)` 统计正常；
3. `summary_table.md` 中 `Attention partition normalization check: PASS`；
4. 上传 `report/hub_upload/`（`< 10 MiB`）至 Hub。
