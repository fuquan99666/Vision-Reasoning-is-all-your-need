# Five Naive Solutions — 算法原理、超参接口与输出规范

本文档记录 `feat/naive-solutions` 分支下 `src/vreason/naive/` 的数学定义、可调超参（`cfg.naive`）以及写入 `records*.jsonl` 的扩展诊断字段。

---

## 1. 模块布局（低耦合设计）

| 文件 | 职责 |
| :--- | :--- |
| `src/vreason/naive/config.py` | 强类型 `NaiveConfig`（注册为 `cfg.naive`）与 M3/M4 条件名解析器 |
| `src/vreason/naive/cache_utils.py` | 兼容 `transformers 4.57 / 5.x` 的 KV 读写、`ReadOnlyCacheView`、fp32 MRoPE 旋转工具 |
| `src/vreason/naive/interventions.py` | 5 个独立的 `BaseIntervention` 策略控制器（互不耦合、可自由组合） |
| `src/vreason/naive/engine.py` | `Qwen3VLNaiveEngine`：复用 `SpanTracker`、`DiagnosticAttentionTracer` 与 `DiagRunResult` |
| `src/vreason/naive/methods.py` | 注册 5 个 CLI 方法并复用 `diagnostics/methods.py` 的分片、续跑与结果落盘 |

---

## 2. 五种方法数学规范与扩展字段

### M1: `naive_prompt` — 先题后图 + 视觉优先 Prefill
- **机制**：
  1. `q_before_img`：将用户输入由 `[Image, Question]` 改为 `[Question, Image]`，使视觉 token 在因果注意力 prefill 阶段能看到问题文本，且在位置上紧贴 `<think>` 起点。
  2. `visual_prefill` / `q_before_img_prefill`：配置视觉优先 `system_prompt`，并在 `<think>\n` 后预填充 `visual_prefill_text`（默认 `"Key visual observations from the image:\n- "`），利用生成前 20 步视觉注意力峰值把关键视觉证据显式写入 CoT 开头。
- **JSONL 扩展字段**：`prompt_reverse_input`, `prompt_use_visual_prefill`, `prompt_prefill_text`。

### M2: `naive_head_floor` — 去 Sink 视觉头相对下限保护
- **背景**：既有 L6/L7 对全部头统一施加固定常数下限 $\tau$，导致非视觉语言头被注入噪声（Kimi 上 −4.1 pp, $p=0.012$）；若直接按前 4 步原始注意力质量选头，又容易被高权重、低 Value 模长（$\|v\| \approx 0$）的 Attention Sink 头误导。
- **机制**（默认在反转输入顺序 `head_floor_reverse_input=true` 下运行，仅作用中/深层 `L8–L35`）：
  - **`causal_delta`（因果输出变化选头）**：step 0 借助 `ReadOnlyCacheView` 跑 1 步仅屏蔽 `image_orig` 的盲态前向，计算每个 `(layer, head)` 的因果输出变化：
    $$s_{l,h}^{\text{causal}} = \frac{\|\mathbf{o}_{l,h}^{\text{full}} - \mathbf{o}_{l,h}^{\text{blind}}\|_2}{\|\mathbf{o}_{l,h}^{\text{full}}\|_2 + 10^{-8}}$$
  - **`value_norm`（Value 范数加权有效视觉贡献，零额外前向）**：跳过前 4 步模板词，在 step 4–11 计算视觉分量范数占比中位数：
    $$s_{l,h}^{\text{val}} = \frac{\|\mathbf{o}_{l,h}^{\text{vis}}\|_2}{\|\mathbf{o}_{l,h}^{\text{vis}}\|_2 + \|\mathbf{o}_{l,h}^{\text{non-vis}}\|_2 + 10^{-8}}$$
  - **`raw_mass`（可选消融）**：前 4 步原始图像注意力质量均值。
  - 选出全局 Top-30% 视觉头（且基线质量 $\ge 10^{-4}$），每头设相对下限 $\tau_{l,h} = \gamma \cdot m_{l,h}^{(0)}$（默认 $\gamma = 0.5$），单步缩放倍率上限 `head_max_scale = 4.0`；非视觉头**零修改**。
- **JSONL 扩展字段**：`head_select_mode`, `head_floor_reverse_input`, `head_top_ratio`, `head_relative_gamma`, `head_calibrated`, `head_selected_count`, `head_candidate_count`, `head_floor_triggered_frac`。

### M3: `naive_cot_window` — StreamingLLM Pre-RoPE 硬窗口 & 软负偏置
- **锚点保护**：所有条件永久保留 `Prefill (System + Image + Question + <think>\n)`（保持原图 3D MRoPE 位置不动）以及解码最初 `cot_sink_tokens = 4` 个 token（Decode Sink，固定在 $p_0 \dots p_0+3$）。
- **硬窗口版（`hard_w256`, `hard_w512`, `hard_w784`）**：
  - 捕获窗口内 CoT 的 Pre-RoPE Key（经 `k_norm` hook，无 `k_norm` 时走 fp32 逆旋转回退）；
  - 当 CoT 长度超过 $4 + W$ 时，驱逐 `prefill_len + 4` 处的最旧非 Sink CoT，并将保留的 $W - 1$ 个窗口 Key 用原生 `rotary_emb` 在 fp32 下重编码至连续位置 $[p_0 + 4, \dots, p_0 + 4 + W - 2]$，新 token 落于 $p_0 + 4 + W - 1$。全程原生 `sdpa`。
- **软负偏置版（`soft_w512_b1`）**：
  - 不驱逐 KV，通过 4D 浮点加性 `attention_mask` 对早于最近 $W=512$ 步且非前 4 步 Sink 的旧 `cot_think` 位置施加固定 `-1.0` pre-softmax 偏置（`</think>` 后的 `cot_answer` 不受影响）。
- **JSONL 扩展字段**：`cot_window_kind`, `cot_window_size`, `cot_sink_tokens`, `cot_soft_bias`, `cot_evictions`, `cot_soft_biased_steps`。

### M4: `naive_mrope` — MRoPE 分数步长（4A）& 原图 Key 原地刷新（4B）
- **4A 全轴等比分数步长（`scale_all_025`）**：`<think>` 内 $p_T^{(t)} = p_H^{(t)} = p_W^{(t)} = p_0 + 0.25 t$（`</think>` 后恢复 $+1$）。
- **4A 仅时间轴 $T$ 慢推进（`scale_t_025`）**：`<think>` 内 $p_T^{(t)} = p_0 + 0.25 t,\; p_H^{(t)} = p_W^{(t)} = p_0 + t$。
- **4B 原图 Key 原地旋转刷新（`refresh_img_256`）**：
  - 每隔 $N = 256$ 个 `<think>` token（以及未满 256 步闭合 `</think>` 时的 `pre-</think>` 兜底触发），从预存的初始 fp32 原图 Key 快照出发，施加标量 3D 偏移 $\Delta = (\text{cur\_rope} - \text{grid\_span} - 16) - \text{orig\_img\_anchor}$（仅当 $\Delta > 0$ 时执行），原地写回各层 KV Cache。严格保持原图内部 2D $(h, w)$ 相对几何且零新增 KV token。
  - 每次刷新同步记入 `injection_events`，`summarize diag --plots` 自动绘制 `lookback_aligned_attention.png`。
- **JSONL 扩展字段**：`mrope_kind`, `mrope_delta`, `mrope_refresh_interval`, `mrope_refresh_offset`, `mrope_refreshes_done`, `mrope_final_pos_thw`。

### M5: `naive_vcd` — 共享 KV 掩码视觉对比解码
- **机制**：每步正常前向得到 $z_{\text{full}}$ 后，通过非侵入式 `ReadOnlyCacheView` 仅将 `image_orig` 列在 `attention_mask` 中置为屏蔽态，跑 1 步盲态前向得到保留完整 CoT 的 $z_{\text{blind}}$，结合标准自适应安全阀（$\alpha = 0.5, \beta = 0.1$）：
  $$z_{\text{guided}}(v) = \begin{cases} 1.5\,z_{\text{full}}(v) - 0.5\,z_{\text{blind}}(v), & p_{\text{full}}(v) \ge 0.1 \cdot \max_w p_{\text{full}}(w) \\ -\infty, & \text{otherwise} \end{cases}$$
- **无损单候选短路（`vcd_lossless_skip=true`）**：当 $\max p_{\text{full}} > \frac{1}{1+\beta} \approx 0.9091$ 时，满足安全阀的候选集在数学上严格仅含唯一元素 $\arg\max z_{\text{full}}$，自动跳过盲态前向零误差提速。
- **JSONL 扩展字段**：`vcd_condition`, `vcd_alpha`, `vcd_beta`, `vcd_applied_steps`, `vcd_skipped_singleton_steps`, `vcd_skipped_gate_steps`, `vcd_flip_argmax_steps`, `vcd_applied_frac`。

---

## 3. 可覆盖超参速查（`--set naive.<key>=<val>`）

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `naive.prompt_conditions` | `["baseline","q_before_img","visual_prefill","q_before_img_prefill"]` | M1 条件列表 |
| `naive.visual_prefill_text` | `"Key visual observations from the image:\n- "` | M1 `<think>` 后预填充前缀 |
| `naive.head_floor_conditions` | `["baseline","causal_delta","value_norm"]` | M2 条件列表（可加 `"raw_mass"`） |
| `naive.head_floor_reverse_input` | `true` | M2 是否反转输入顺序 |
| `naive.head_top_ratio` | `0.30` | M2 全局筛选视觉头比例 |
| `naive.head_relative_gamma` | `0.50` | M2 相对下限比例 $\gamma$ |
| `naive.head_max_scale` | `4.0` | M2 单步最大放大倍率护栏 |
| `naive.cot_window_conditions` | `["baseline","hard_w256","hard_w512","hard_w784","soft_w512_b1"]` | M3 条件列表（支持任意 `hard_w<N>` / `soft_w<N>_b<B>`） |
| `naive.cot_sink_tokens` | `4` | M3 保留的解码前 $S$ 步 Sink 数 |
| `naive.mrope_conditions` | `["baseline","scale_all_025","scale_t_025","refresh_img_256"]` | M4 条件列表（支持任意 `scale_all_*`/`scale_t_*`/`refresh_img_*`） |
| `naive.mrope_refresh_offset` | `16` | M4B 目标锚点偏移 `cur_rope - grid_span - offset` |
| `naive.mrope_refresh_on_think_end_if_none` | `true` | M4B `pre-</think>` 兜底刷新开关 |
| `naive.vcd_conditions` | `["baseline","vcd_always"]` | M5 条件列表（可选 `"vcd_answer_only"`, `"vcd_high_entropy"`） |
| `naive.vcd_alpha` / `naive.vcd_beta` | `0.5` / `0.1` | M5 对比强度与安全阀截断阈值 |
| `naive.vcd_lossless_skip` | `true` | M5 数学无损单候选短路开关 |
