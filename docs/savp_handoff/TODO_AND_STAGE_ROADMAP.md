# SAVP-CoT 分阶段开发与去启发式实验路线图（TODO & 验收规范）

> **HRBench 更新** 首次运行请在仓库根目录执行 `python -m vreason.diagnostics.hrbench`。在 `data/hrbench_splits/` 中使用 `dev.tsv` 40 题校准，`pilot10.tsv` 和 `pilot30.tsv` 是其子集。冻结参数后仅用 `eval.tsv` 160 题评测。显式设置 `diag.data_path`，保持 `savp.sample_offset=0`。下文偏移 200 的校准方法仅适用于 MathVista。

本文档记录 `feat/zyy` 分支下 **5 个解耦实验阶段（Stage 0 → Stage 4）**、**5 组反启发式立论实验（H1–H5）**、Debug 定位树以及最终报告必须收集的全部数据字段。

---

## 一、 代码与文档完成状态（开发组已交付 `[x]` / 实验组上卡执行 `[ ]`）

- [x] 建立 `feat/zyy` 分支并实现 `src/vreason/savp/` 全套 8 个核心模块（Stage 0–4 全能力 + H1–H5 对照接口）
- [x] 注册 `savp_cot` / `savp_calib` CLI 方法与 `savp` 分析汇总插件
- [x] 输出 8 份即插即用 JSON 预设配置（`configs/savp/*.json`）
- [x] 通过本地 CPU 单元测试与 Mock 检验（`tests/test_savp.py`）
- [ ] **GPU 阶段 0**：下载 `grounding-dino-tiny` & `siglip2-base-patch16-384`，跑通外部检测单测 + H1 校准集定标
- [ ] **GPU 阶段 1**：运行 `stage1_decode_ctrl.json`（早停 + 终答 APCD），验证降耗时且 MathVista 无误伤
- [ ] **GPU 阶段 2**：运行 `stage2_static_pool.json`（静态 Pre-CoT 视觉池），验证高分感知涨点
- [ ] **GPU 阶段 3**：运行 `stage3_dynamic_pool.json`（3a 无重置 → 3b 原子 Context Reset），验证动态扩池增益
- [ ] **GPU 阶段 4**：运行 `stage4_full_ablation.json`（Value-Sink 净化 + 3D M-RoPE 原地重锚 vs PRCR 追加）
- [ ] **去启发式矩阵**：运行 H2 (`exp_h2_trigger_gate.json`)、H3 (`exp_h3_write_gate.json`)、H4 (单变量平坦度扫描) 与 H5 (`Qwen3-VL-8B-Instruct` 对照)

---

## 二、 五阶段渐进实验与 Debug 检查单（严禁跳步联调）

> **核心原则**：每阶段先用 `--set runtime.smoke=true` 跑 2 题验证零报错，再在单一基准跑 `30 题 Pilot`（加 `--set dataset.max_samples=30 runtime.resume=true`），确认指标与 `cases_review.md` 健康后再去掉 `max_samples=30` **零浪费续跑全量**。

### Stage 0：离线信号定标 + 外部检测器独立单测（零 VLM 显存耦合）
- **配置**：`configs/savp/stage0_saliency_check.json` + `configs/savp/stage0_calib_split.json`
- **做什么**：
  1. 用 `savp_calib`（`calib_mode=saliency_check`）在不加载 Qwen3-VL 的情况下，对 `V*Bench` (30)、`HRBench-8K` (30)、`MathVista_MINI` (30) 跑通“短语清洗 → Grounding DINO → SigLIP-2 兜底 → WriteGate 画框”。
  2. 在零重叠校准切分 `[200:260)`（`HRBench-8K` 60 题 + `MathVista_MINI` 60 题，共 120 题）跑原生 `baseline`，再用 `savp_calib`（`calib_mode=fit_thresholds`）自动导出 `calibration_params.json`。
- **过关门槛（Gate 0）**：
  - 打开 `<out>/saliency_previews/*.png`：`V*Bench`/`HRBench` 目标框准确，`MathVista` 纯代数几何不乱出全图废框（`mean_admitted_area_ratio <= 0.45`）；
  - 外部调用耗时 `latency_ms_p50 < 100 ms`；
  - `calibration_params.json` 成功生成冻结超参（后续 Stage 1–4 通过 `--set savp.calibration_file=...` 引用后**全程冻结**）。

### Stage 1：纯解码控制基座（早停 + 终答 APCD，KV 只增不删）
- **配置**：`configs/savp/stage1_decode_ctrl.json`
- **对比条件**：`baseline`、`early_stop_only`、`apcd_only`、`stage1_ctrl`
- **做什么**：在不引入外部检测与视觉裁剪的前提下，先行验证相对熵早停与终答 APCD 的独立收益。
- **过关门槛（Gate 1）**：
  - `MathVista_MINI` 上 `stage1_ctrl` 掉点 `<= 1.0 pp`（无误杀数学推导），且 `Trunc (%)` 相比 `baseline` 下降；
  - 简单题因 `early_stopped` 平均耗时明显低于原版（`latency_ratio <= 0.85x`），为 Stage 2–4 腾出时间预算。
- **若不达标如何 Debug**：
  - 若 `MathVista` 掉点 `> 1.5 pp` 且日志显示 `early_stop_reason="relative_convergence"` 过多：检查 `savp_metrics_table.md` 中的 `Early-Stop (%)`，通过 `--set savp.gamma_stop=0.45` 或 `savp.min_think_tokens=64` 收紧早停。
  - 若 `apcd_flip_argmax_steps` 几乎为 `0` 且 `apcd_applied_steps == 0`：检查 `apcd_max_answer_tokens` 是否覆盖到了 `\boxed{}` / `Answer:` 位置。

### Stage 2：静态 Pre-CoT 视觉池 + Stage 1（零中途 KV 手术）
- **配置**：`configs/savp/stage2_static_pool.json`
- **对比条件**：`baseline`、`stage1_ctrl`、`stage2_static`
- **做什么**：仅在开局由原问题 $Q$ 切出 1–3 张高分局部 Crop，直接由官方 `processor` 多图接口完成标准初始 Prefill，测试高分局部池 + APCD 在细粒度感知上的真实增益。
- **过关门槛（Gate 2）**：
  - `V*Bench` 与 `HRBench-8K` 显著高于 `baseline` 与 `stage1_ctrl`；
  - 检查 `pool_crops/*.png` 确认为高分辨率清晰局部图，且 `Latency Ratio <= 1.15x`。

### Stage 3：Mid-CoT 被动监听动态扩池 + 原子 Context Reset
- **配置**：`configs/savp/stage3_dynamic_pool.json`
- **对比条件**：`stage2_static`、`stage3a_dyn_noreset`（只增量挂载不删旧 KV）、`stage3_full`（有新 Crop 时回滚至句末干净锚点 `AnchorCheckpoint`）
- **做什么**：先验证 `3a` 增量挂载无报错且 `Attention partition normalization check: PASS`，再对比 `3b` (`stage3_full`) 物理清除高熵错链后的增益。
- **过关门槛（Gate 3）**：
  - 全程零 `AssertionError`（`cache_seq_len == span_tracker.total_len` 与分区和 `1.0` 全部通过）；
  - `cases_review.md` 中可观察到 `[SAVP MOUNT ... pruned=N]` 确实截断了摇摆错链并修正了后续推理；
  - `stage3_full` 综合三基准平均 Acc 优于 `stage2_static`，且 `Latency Ratio <= 1.20x`。
- **若不达标如何 Debug**：
  - 若 `triggers_fired` 均值接近 `0`：适当下调 `--set savp.z_trig=1.6` 或缩短 `savp.min_trigger_gap=48`；
  - 若 `context_tokens_pruned` 过大导致漏答：检查 `is_sentence_boundary` 落锚是否过早，可观察 `stage3a_dyn_noreset` vs `stage3_full` 差值决定是否只保留高阈值 Reset。

### Stage 4：底层 KV 深化（Value-Norm Visual Sink 净化 + 3D M-RoPE 原地重锚）与完整消融
- **配置**：`configs/savp/stage4_full_ablation.json`
- **对比条件**：`baseline`、`stage1_ctrl`、`stage2_static`、`stage3_full`、`stage4_full`（`sink_mode=mask + inplace_mrope`）、`stage4_prcr_append`（对照组：重追加整块全局图）
- **额外可选消融**：对比 `--set savp.sink_mode=prune_kv`（物理删除冗余背景 Sink KV）与默认 `sink_mode=mask`。
- **过关门槛（Gate 4）**：
  - `stage4_full` 与 `stage4_prcr_append` 对比：验证零 KV 膨胀的 `inplace_mrope` 是否在保持同级别准确率的同时显著降低耗时倍率（目标 `<= 1.20x`）；
  - 汇总生成四阶段完整消融表（`savp_metrics_table.md` + `summary_table.md`）。

---

## 三、 五组“去启发式”立论实验设计（H1–H5）

用于彻底回应“阈值、门控、筛选规则是否纯靠经验拍脑袋”的质疑：

| 编号 | 实验名称 | 执行配置 / 命令 | 核心对照逻辑与预期结论 |
| :---: | :--- | :--- | :--- |
| **H1** | 零重叠校准集 ROC & Youden's $J$ 定标 | `stage0_calib_split.json` (`sample_offset=200`) + `savp_calib` (`calib_mode=fit_thresholds`) | 在 `[200:260)` 校准集上分离 `Instruct✓ Thinking✗` 与 `Instruct✗ Thinking✓`，用 **Youden's $J$** 自动导出 `z_trig`、`gamma_stop` 并导出 `calibration_params.json`，后续全评测集 `[0:200)` **100% 冻结复用**。 |
| **H2** | 触发门控五路证伪实验 | `configs/savp/exp_h2_trigger_gate.json` | 对比 `trig_never`、`trig_periodic_512`、**`trig_random_matched`（代码内置逐样本等预算随机触发）**、**`trig_entropy_only`（删掉人工反思词表）**、`trig_keyword_only`、`trig_adaptive`。证明自适应触发显著优于同预算随机与定时盲触发（McNemar $p<0.05$），且纯熵版保留主要增益。 |
| **H3** | 显著性与 Write Gate 五路证伪 | `configs/savp/exp_h3_write_gate.json` | 对比 `pool_grid`（四宫格切块）、`pool_random`（随机框）、`pool_self_attn`（VLM 内部注意力）、`pool_gdino_top1_nogate`（砍掉 `box_threshold` 与面积门控）、`pool_gdino_siglip`（完整方案）。证明收益非“多图放大红利”，外部模型显著优于内部 Sink 污染热图，且 Write Gate 保护数学题不掉点。 |
| **H4** | 单变量 $\pm 50\%$ 平坦度敏感性扫描 | 在 `V*Bench` 或 `MathVista` 上使用 `--set` 扫描单变量 | 对 `savp.z_trig` (`1.4, 1.7, 2.0, 2.4, 2.8`)、`savp.gamma_stop` (`0.40, 0.50, 0.60, 0.70, 0.80`)、`savp.box_threshold` (`0.20, 0.25, 0.30, 0.38, 0.45`)、`savp.max_reflections` (`1, 2, 3, 4`)、`savp.apcd_alpha` (`0.0, 0.25, 0.5, 0.75, 1.0`) 做单变量扰动，绘制 $1\times 5$ 平坦度曲线，展示宽高原区。 |
| **H5** | 冻结参数三基准闭环 + 同底座 Instruct 对照 | 使用同一份冻结 `calibration_params.json` 跑完 `V*Bench (191)`、`HRBench-8K (160)`、`MathVista_MINI (200)` | 证明同一套冻结参数同时实现：**细粒度/高分感知反超或追平 Instruct** + **数学推理保持 Thinking 优势（Do-No-Harm）** + **耗时倍率 `<= 1.20x`**。 |

---

## 四、 每次实验必须记录的数据与输出字段规范

运行 `python -m vreason summarize savp --root results/<dir> --plots` 后，自动在 `results/<dir>/report/` 生成以下标准化产物：

1. **`summary_table.md` & `summary.json`**：
   - 准确率 `Acc (%)`、`Δ vs Baseline (pp)`、`Rescue / Harm` 与精确配对 `McNemar p` 值；
   - `Avg Gen Tokens`、`Trunc (%)`（严查是否因 8192 截断，必要时扩到 `16384`）、`Unparsed (%)`（红线 `< 2%`）；
   - 浅/中/深层语义分区注意力归一化自检：`Attention partition normalization check: PASS (max |sum - 1.0| < 0.02)`。
2. **`savp_metrics_table.md`（SAVP 专属看板）**：
   - `Latency (s)` 与 **`Lat Ratio (× vs Baseline)`**（明确标记 `<= 1.20x` 红线 `PASS / OVER`）；
   - `Early-Stop (%)`、`Triggers`、`Static/Dyn Crops`、`Resets (Pruned)`、`Sink (%)`、`Reanchors`、`APCD (Flips)`。
3. **`records*.jsonl` 逐样本扩展字段**（供 H1 定标与深度病例分析）：
   - `warmup_mu0`, `warmup_sigma0`, `max_entropy_z`, `min_recent_mu_ratio`
   - `early_stopped`, `early_stop_reason`
   - `triggers_fired`, `trigger_reasons`, `static_crops_mounted`, `dynamic_crops_mounted`, `pool_slot_meta`
   - `context_resets`, `context_tokens_pruned`, `sink_detected_count`, `sink_dropped_frac`, `mrope_reanchors`
   - `apcd_applied_steps`, `apcd_skipped_singleton_steps`, `apcd_flip_argmax_steps`, `saliency_calls`, `saliency_latency_ms`
4. **`hub_upload/`（自动控制 `< 10 MiB`，含 `MANIFEST.txt`）**：
   - 包含 `summary.json`、`summary_table.md`、`savp_metrics_table.md`、`cases_review.md` 与核心 PNG 图表，直接供 `expctl.py upload` 上传 Hub；原始 `records*.jsonl`、`spatial_maps/` 与 `pool_crops/` 留存服务器。
