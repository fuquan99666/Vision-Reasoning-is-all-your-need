# Qwen3-VL-8B-Thinking 五种 Naive 缓解方案交接与执行指南（GPU 实验组 / Agent 版）

> **适用分支**：`feat/naive-solutions`（基于 `feat/diagnostic-experiments`，完全复用其数据适配器、评分器、多深度注意力采集与一键出图管线）
> **目标模型**：`Qwen3-VL-8B-Thinking`（M1 / M3 / M5 亦天然适合跨模型迁移对照）
> **推荐核心基准（可按需自行替换）**：`V*Bench`（191）+ `HRBench-8K`（200）+ `MathVista_MINI`（200）；保持与诊断套件一致的 **`191 + 200 + 200`** 配比与样本规模即可横向对比
> **算法原理与输出字段规范**：见 [METHOD_DESIGN_AND_API.md](./METHOD_DESIGN_AND_API.md)

---

## 1. 环境准备与 5 方法一键冒烟验证（必做）

```bash
git checkout feat/naive-solutions
pip install -e .
pip install matplotlib>=3.8   # 仅出图需要
python -m vreason check
python -m vreason list        # 应看到 naive_prompt / naive_head_floor / naive_cot_window / naive_mrope / naive_vcd
```

如果模型与数据位于服务器共享盘：

```bash
export VREASON_ROOT=/path/to/root_containing_models_data_results
```

### 必跑：单卡 2 分钟 Smoke Test（2 题 × 64 tokens）

在任何正式任务启动前，先执行以下冒烟命令（M3 与 M4 在 smoke 模式下会自动缩短窗口与刷新间隔，保证驱逐/软偏置/旋转刷新分支真实执行）：

```bash
MODEL=Qwen3-VL-8B-Thinking

python -m vreason run naive_prompt     --model $MODEL --output results/smoke_m1 --gpu 0 --config configs/naive/m1_prompt_prefill.json   --set runtime.smoke=true
python -m vreason run naive_head_floor --model $MODEL --output results/smoke_m2 --gpu 0 --config configs/naive/m2_visual_head_floor.json --set runtime.smoke=true
python -m vreason run naive_cot_window --model $MODEL --output results/smoke_m3 --gpu 0 --config configs/naive/m3_cot_window.json       --set runtime.smoke=true
python -m vreason run naive_mrope      --model $MODEL --output results/smoke_m4 --gpu 0 --config configs/naive/m4_mrope_control.json    --set runtime.smoke=true
python -m vreason run naive_vcd        --model $MODEL --output results/smoke_m5 --gpu 0 --config configs/naive/m5_kv_vcd.json           --set runtime.smoke=true

# 验证汇总、可视化与 Hub 打包全链路
for d in smoke_m1 smoke_m2 smoke_m3 smoke_m4 smoke_m5; do
  python -m vreason summarize diag --root results/$d --plots
done
```

**冒烟通过标准**：
1. 5 个任务全部零报错退出；
2. 每个目录的 `report/summary_table.md` 底部均显示 `Attention partition normalization check: PASS (max |sum - 1.0| < 0.02)`；
3. `report/figures/` 生成完整 PNG 图表，`report/hub_upload/MANIFEST.txt` 已就绪。

---

## 2. 五个 Naive 任务包总览与标准运行命令

| 任务包 | CLI Method | 预设配置 | 默认对比条件 | 额外显存/耗时 |
| :---: | :--- | :--- | :--- | :---: |
| **M1** | `naive_prompt` | `configs/naive/m1_prompt_prefill.json` | `baseline`, `q_before_img`, `visual_prefill`, `q_before_img_prefill` | **0%** |
| **M2** | `naive_head_floor` | `configs/naive/m2_visual_head_floor.json` | `baseline`, `causal_delta`, `value_norm`（全反转输入，$\gamma=0.5$） | 中（L8–35 eager） |
| **M3** | `naive_cot_window` | `configs/naive/m3_cot_window.json` | `baseline`, `hard_w256`, `hard_w512`, `hard_w784`, `soft_w512_b1`（均保留前 4 步 Decode Sink） | **负/极低**（全程 SDPA） |
| **M4** | `naive_mrope` | `configs/naive/m4_mrope_control.json` | `baseline`, `scale_all_025`, `scale_t_025`, `refresh_img_256`（含 `pre-</think>` 兜底） | **~0%**（全程 SDPA） |
| **M5** | `naive_vcd` | `configs/naive/m5_kv_vcd.json` | `baseline`, `vcd_always`（$\alpha=0.5, \beta=0.1$，无损单候选短路） | 低~中（仅多候选步 2× 单步） |

### 单基准运行模板（以 `V*Bench` 为例，切换基准方法见下）

```bash
# M1: 先题后图 + 视觉信息 Prefill
python -m vreason run naive_prompt --model Qwen3-VL-8B-Thinking \
  --output results/naive_m1_vstar --gpu 0 \
  --config configs/naive/m1_prompt_prefill.json --set runtime.resume=true

# M2: 去 Sink 视觉头相对下限保护 (gamma=0.5)
python -m vreason run naive_head_floor --model Qwen3-VL-8B-Thinking \
  --output results/naive_m2_vstar --gpu 0 \
  --config configs/naive/m2_visual_head_floor.json --set runtime.resume=true

# M3: StreamingLLM Pre-RoPE 硬窗口 (256/512/784) + 软负偏置 (-1, W=512)
python -m vreason run naive_cot_window --model Qwen3-VL-8B-Thinking \
  --output results/naive_m3_vstar --gpu 0 \
  --config configs/naive/m3_cot_window.json --set runtime.resume=true

# M4: MRoPE 4A 分数步长 (全轴 / 仅T轴 0.25) + 4B 原图 Key 原地刷新 (N=256 + 兜底)
python -m vreason run naive_mrope --model Qwen3-VL-8B-Thinking \
  --output results/naive_m4_vstar --gpu 0 \
  --config configs/naive/m4_mrope_control.json --set runtime.resume=true

# M5: 共享 KV 掩码视觉对比解码 (alpha=0.5, beta=0.1)
python -m vreason run naive_vcd --model Qwen3-VL-8B-Thinking \
  --output results/naive_m5_vstar --gpu 0 \
  --config configs/naive/m5_kv_vcd.json --set runtime.resume=true
```

### 切换基准与多卡分片（完全同 `diag_*`）

- 切 `HRBench-8K (200 题)`：追加 `--set diag.benchmark=hrbench dataset.subset=HRBench8K dataset.max_samples=200 diag.shuffle_samples=true`
- 切 `MathVista_MINI (200 题)`：追加 `--set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200`
- 切任意自定义 TSV/JSONL：追加 `--set diag.benchmark=tsv diag.data_path=/path/to/bench.tsv dataset.max_samples=200`
- **4 卡并行 + 断点续跑**：
```bash
for i in 0 1 2 3; do
  python -m vreason run naive_mrope --model Qwen3-VL-8B-Thinking \
    --output results/naive_m4_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/naive/m4_mrope_control.json --set runtime.resume=true &
done
wait
python -m vreason summarize diag --root results/naive_m4_vstar --plots
```

---

## 3. 推荐执行节奏：先跑 30 题 Pilot 定标 → 算法组远程审阅 → 全量放量

> **零浪费技巧**：直接写正式目录并加 `--set dataset.max_samples=30 runtime.resume=true`；算法组确认无需改超参后，去掉 `max_samples=30` 续跑即可复用前 30 题。

每个任务包 30 题 Pilot 的关键核查点：
1. **M1 (`naive_prompt`)**：打开 `cases_review.md`，确认 `q_before_img_prefill` 在 `[PREFILL] Key visual observations from the image:\n- ` 后正常顺着列出视觉要点并正常闭合 `</think>` 输出 `Answer: $LETTER`，未出现格式跑偏。
2. **M2 (`naive_head_floor`)**：查看 `records.jsonl` 中的 `head_calibrated`、`head_selected_count`、`head_floor_triggered_frac`，确认 `causal_delta` 与 `value_norm` 均成功选中 ~30% 候选头且未导致文本乱码或耗时异常。
3. **M3 (`naive_cot_window`)**：查看 `cot_evictions`（硬窗口）与 `cot_soft_biased_steps`（软偏置），确认长思维链题实际触发了驱逐/偏置，且 `Attention partition normalization check: PASS`；检查 `hard_w256` 是否出现重复循环（若有则说明 256 偏短，看 `hard_w512`/`hard_w784`）。
4. **M4 (`naive_mrope`)**：检查 `scale_all_025` 与 `scale_t_025` 输出文本是否流畅无复读；检查 `refresh_img_256` 的 `mrope_refreshes_done` 及 `report/figures/lookback_aligned_attention.png` 是否清晰看到刷新后原图注意力跃升。
5. **M5 (`naive_vcd`)**：检查 `vcd_applied_frac`、`vcd_skipped_singleton_steps`、`vcd_flip_argmax_steps` 及平均耗时；确认对比解码未破坏答案格式或引发异常截断。

---

## 4. 防截断、防 OOM 与结果上传红线

1. **禁止调小 `generation.max_new_tokens`（预设 `8192`），可按需提至 2 倍上限 `16384`**：简单题遇 `EOS` 会自动早停，不会浪费算力；**跑实验过程中若遇到思考链偏长或 `Trunc (%) > 10%`（尤其在数学/高分辨率或 M1/M3/M4 干预下），可直接将截断长度提高至当前限制的 2 倍即 `16384`**：
   ```bash
   --set generation.max_new_tokens=16384
   ```
   并在最终汇报中注明实际使用的 `max_new_tokens`。
2. **若遇 CUDA OOM**：优先调低 `--set generation.max_pixels=2097152`（或 `1048576`）或放宽 `diag.attn_every=64`，并在汇报中注明。
3. **结果汇总与上传**：每次跑完执行 `python -m vreason summarize diag --root results/<dir> --plots`，仅上传 `report/hub_upload/`（自动控制 `< 10 MiB`，内含 `MANIFEST.txt`）至 Hub；原始 `records*.jsonl` 与 `spatial_maps/` 保留在服务器 `shared-data/`。

---

## 5. 可直接复制给 GPU 实验组 Coding Agent 的执行 Prompt

```text
你是本课题实验组的自动化实验执行 Agent。请在当前 GPU 服务器上运行 feat/naive-solutions 分支的 Naive 视觉注意力缓解方法实验，并产出可视化报告与 Hub 上传包。

【任务信息】
- 仓库与分支：Vision-Reasoning-is-all-your-need，分支 feat/naive-solutions
- Hub 实验 ID：<EXP_ID>
- 任务包：<M1=naive_prompt | M2=naive_head_floor | M3=naive_cot_window | M4=naive_mrope | M5=naive_vcd>
- 配置文件：configs/naive/<CONFIG_JSON>
- 目标模型：Qwen3-VL-8B-Thinking
- 目标基准：<BENCHMARK>（推荐按 V*Bench 191 + HRBench-8K 200 + MathVista_MINI 200 规模执行；可用 diag.benchmark=tsv|jsonl + diag.data_path 替换为服务器已有同类基准）
- 可用 GPU：<GPU_IDS>（如 0 或 0,1,2,3）
- 输出目录：results/<EXP_ID>_<BENCHMARK>

【必须遵守的操作规范与红线】
1. 禁止私自修改 src/vreason/ 下的算法与引擎代码；所有参数调整仅通过 --config 与 --set 完成。
2. 先执行 python -m vreason check 与 python -m vreason list 确认 5 个 naive_* 方法均已注册。
3. 必须先跑 --set runtime.smoke=true（2 题冒烟）并执行 python -m vreason summarize diag --root <smoke_dir> --plots，确认无报错且 summary_table.md 显示 Attention partition normalization check: PASS。
4. 冒烟通过后，先在首个基准跑 30 题 Pilot（--set dataset.max_samples=30 runtime.resume=true）并出图，将 summary_table.md、Trunc (%)、关键扩展指标（见 docs/naive_handoff/EXPERIMENT_GROUP_GUIDE.md 第 3 节）及典型样例汇报给我与算法组确认，确认无误后去掉 max_samples=30 并保持 runtime.resume=true 多卡续跑全量（复用前 30 题零浪费）。
5. 防截断红线：禁止把 generation.max_new_tokens 从 8192 调小；跑实验过程中如发现思考偏长或 Trunc (%) > 10%，可直接提高至当前限制的 2 倍即 16384（--set generation.max_new_tokens=16384，简单题遇 EOS 会自动早停），并在汇报中写明。若 OOM 仅允许下调 generation.max_pixels=2097152 或放宽 diag.attn_every=64 并注明。若出现代码 traceback，保留完整日志立即停止并反馈给算法开发组。
6. 全部 shard 结束后执行 python -m vreason summarize diag --root <output_dir> --plots，按 report/hub_upload/MANIFEST.txt 上传 < 10 MiB 报告与图表至 Hub，并将核心结论回复给我。
```
