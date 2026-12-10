## 背景与假设

长思维链不断把旧 CoT 文本填入 softmax 分母，既稀释初始图像注意力，又强化早期语言惯性。参考 StreamingLLM，本实验反向从**压缩分母**切入，始终保持 `Prefill (System + Image + Question + <think>\n)`（含原图 3D MRoPE 坐标）与**解码前 4 步 token（Decode Sink）**锚定不动，严格对比 5 组条件：
1. `baseline`：标准全量 KV 推理；
2. `hard_w256` / `hard_w512` / `hard_w784`：硬 CoT 窗口，驱逐超窗旧 CoT，并对保留的最近 $W$ 个 CoT 执行 StreamingLLM **Pre-RoPE 连续位置重编码**；
3. `soft_w512_b1`：软窗口（$W = 512$，保留前 4 步 Decode Sink），不驱逐 KV，仅对超窗旧 `cot_think` 的 pre-softmax logits 施加固定 `-1.0` 偏置。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/naive-solutions`
- **方法与配置**：`naive_cot_window` + `configs/naive/m3_cot_window.json`
- **模型**：`Qwen3-VL-8B-Thinking`
- **推荐基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md`

## 标准执行命令

```bash
# 1. 冒烟验证（smoke 模式自动用 W=16 验证驱逐与软偏置路径）
python -m vreason run naive_cot_window --model Qwen3-VL-8B-Thinking \
  --output results/smoke_m3 --gpu 0 \
  --config configs/naive/m3_cot_window.json --set runtime.smoke=true
python -m vreason summarize diag --root results/smoke_m3 --plots

# 2. 30 题 Pilot 定标
python -m vreason run naive_cot_window --model Qwen3-VL-8B-Thinking \
  --output results/naive_m3_vstar --gpu 0 \
  --config configs/naive/m3_cot_window.json \
  --set dataset.max_samples=30 runtime.resume=true
python -m vreason summarize diag --root results/naive_m3_vstar --plots

# 3. 正式全量
python -m vreason run naive_cot_window --model Qwen3-VL-8B-Thinking \
  --output results/naive_m3_vstar --gpu 0 \
  --config configs/naive/m3_cot_window.json --set runtime.resume=true
python -m vreason summarize diag --root results/naive_m3_vstar --plots
```

## 验收标准与防截断提醒
1. **防截断（重要）**：默认 `generation.max_new_tokens=8192`（遇 EOS 自动早停），**禁止调小**；跑实验过程中截断长度可直接提高至当前限制的 2 倍即 **`16384`**（`--set generation.max_new_tokens=16384`），充分观察长思考下窗口机制的稳定性；
2. 核查 `summary_table.md` 中 `Attention partition normalization check: PASS`（硬窗口驱逐后各区域质量仍严格和为 1.0）；
3. 核查 `cot_evictions` / `cot_soft_biased_steps` 及 `cases_review.md` 中硬窗口长链输出无乱码/死循环；
4. 上传 `report/hub_upload/`（`< 10 MiB`）至 Hub。
