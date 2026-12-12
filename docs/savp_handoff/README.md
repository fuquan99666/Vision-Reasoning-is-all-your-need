# SAVP-CoT（`feat/zyy`）架构总览、底层修正与技术手册

> **SAVER-Active / SAVER-Full**　[版本入口、复现命令与 VLM 视觉推理观察](SAVER_VLM_OBSERVATIONS.md) · [实验明细](SAVER_DYNAMIC_SEARCH.md)

> 课程汇报与下一轮开发请先看 [SAVER 故事线、Dev45 证据与两天实验计划](SAVER_REPORT_PLAN.md)。下文保留早期完整技术方案，本轮仅使用已有的 45 道开发题。

> **HRBench 更新** 首次运行请在仓库根目录执行 `python -m vreason.diagnostics.hrbench`。在 `data/hrbench_splits/` 中使用 `dev.tsv` 40 题校准，`pilot10.tsv` 和 `pilot30.tsv` 是其子集。冻结参数后仅用 `eval.tsv` 160 题评测。显式设置 `diag.data_path`，保持 `savp.sample_offset=0`。下文偏移 200 的校准方法仅适用于 MathVista。

[Phase 1 静态视觉池开发结果与复现步骤](PHASE1_STATIC.md)

> **分支**：`feat/zyy`（基于 `feat/naive-solutions` 开发，完全保留 `visualswap`、`diag_*` 与 `naive_*` 模块及单测）  
> **目标模型**：`Qwen3-VL-8B-Thinking`（主开发/干预对象）+ `Qwen3-VL-8B-Instruct`（对照上限基线）  
> **锁定评测三件套**：`V*Bench`（191）+ `HRBench-8K`（160）+ `MathVista_MINI`（200），共 **551** 题；HRBench 用 dev.tsv 校准，仅 MathVista 使用切分 `[200:260)`（`sample_offset=200`）。

---

## 1. 核心架构与模块文件全景（`src/vreason/savp/`）

SAVP-CoT（Saliency-Anchored Visual Pool for Training-Free CoT）在原生 `<think>` 解码流之外挂载一个**零分布破坏的被动推理调度器（Passive Runtime Controller）**，全部模块均采用**懒加载（Lazy Import）**，在无 GPU / 无 `torch` 的本地环境中也能零报错完成配置校验、CLI 列表、离线校准与结果分析。

| 文件路径 | 核心类 / 函数 | 职责与解决的核心问题 |
| :--- | :--- | :--- |
| [config.py](../../src/vreason/savp/config.py) | `SavpConfig`, `ConditionProfile`, `resolve_condition_profile()` | 注册强类型配置段 `cfg.savp`；将所有阶段预设（`stage1_ctrl` ~ `stage4_full`）、H2 门控证伪（`trig_*`）、H3 显著性证伪（`pool_*`）映射为正交标志位。 |
| [calibration.py](../../src/vreason/savp/calibration.py) | `OnlineEntropyTracker`, `extract_visual_subqueries()`, `compute_roc_youden()`, `calibrate_from_records()` | **去绝对常数核心**：用样本内 Warmup 中位数/MAD + 因果 EMA 计算相对 Z-score；基于 VCD $\beta$ 推导早停熵界；零 LLM 提取视觉名词短语；提供 H1 离线 Youden's $J$ ROC 定标器。 |
| [saliency.py](../../src/vreason/savp/saliency.py) | `SaliencyExpert`, `CandidateRegion`, `run_saliency_sanity_check()` | **外部语言-视觉显著性专家**：原生 HF `grounding-dino-tiny` + `siglip2-base-patch16-384`（13-tile 单批多尺度兜底热图，砍掉 SAM），优先解析本地 `models/`，并内置 `self_attn` / `grid` / `random` / `none` 供 H3 对照。 |
| [pool.py](../../src/vreason/savp/pool.py) | `StructuredVisualPool`, `CropSlot`, `GlobalVisualSlot`, `pad_and_crop_highres()` | **双层视觉池 + Write Gate**：CPU 侧管理高清原图 10% Padding 裁块、`IoU < 0.6` 去重、面积 `[0.01, 0.70]` 过滤与 `max_slots=3` 容量上限；GPU 侧绑定 KV 列索引与 fp32 Key 快照。 |
| [cache_ops.py](../../src/vreason/savp/cache_ops.py) | `AnchorCheckpoint`, `truncate_cache()`, `detect_visual_sinks_mad()`, `compact_cache_and_spans()`, `reanchor_visual_runs_3d_mrope()` | **KV 手术安全底座**：句末干净锚点与原子 4 元组回滚；`verify_cache_span_invariant` 硬断言；基于 $\|V\|_2$ MAD 离群的 Visual Sink 净化（避开 `k_norm` 陷阱且永不碰 `<BOS>`）；Stage 4 零膨胀 fp32 3D M-RoPE 同态重锚。 |
| [engine.py](../../src/vreason/savp/engine.py) | `Qwen3VLSavpEngine`, `SavpRunResult` | **端到端流式控制器**：串联 Pre-CoT 静态入池、流式 `</think>` 早停、Mid-CoT 动态 DeepStack Chunk Prefill 挂载、Context Reset、3D M-RoPE 原地重锚及终答 APCD 对比解码。 |
| [methods.py](../../src/vreason/savp/methods.py) | `SavpCotMethod` (`savp_cot`), `SavpCalibMethod` (`savp_calib`) | 对接 `vreason run`：支持 `sample_offset` 无重叠切分、多卡 `--shard-index/--shard-count`、`runtime.resume=true`、H2 **逐题等预算随机对照**、2 题 `runtime.smoke=true` 冒烟。 |
| [analysis.py](../../src/vreason/savp/analysis.py) | `compute_savp_breakdown()`, `render_savp_markdown()` (`summarize savp`) | 复用 `summarize diag --plots` 全部图表与 `< 10 MiB` Hub 打包，额外生成 `savp_metrics_table.md`（显式核查耗时倍率 `<= 1.20x` 红线、早停率、入池数、重置截断 Token、Sink 过滤率与 APCD 翻转率）。 |

---

## 2. 五处底层机制隐患的源码级修正说明

对照 `Qwen3-VL` 官方源码（`modeling_qwen3_vl.py`），本分支已将全部 5 处隐患从物理机制与代码断言上彻底修复：

1. **修正 1：动态 Crop 走 ViT + DeepStack 因果增量 Chunk Prefill（禁止孤立抽 KV 硬拼）**
   - `Qwen3-VL` 在 LLM 前几层通过 `_deepstack_process` 向视觉隐状态加性注入多层 ViT `deepstack_features`。孤立跑 `crop_img` 再拷出 `K/V` 会丢失 DeepStack 且缺失 `<BOS>` Sink 支撑。
   - **代码实现**：`engine.py` 的 `_encode_crop_features()` 仅编码高分局部 Crop，随后由 `_build_visual_mount_chunk()` + `_forward_lm_chunk(..., visual_pos_masks=..., deepstack_visual_embeds=...)` 做一次轻量因果增量 Prefill（单 Crop 仅 ~150–250 tokens，GPU 并行耗时 `< 20 ms`），100% 保留 DeepStack 与真实因果 $(K, V)$。
2. **修正 2：用 `||V||_2` 替代 `k_norm` 后 Key 模长做 Visual Sink 识别，保护 `<BOS>` 且保留稀疏坐标**
   - `Qwen3VLTextAttention` 在 RoPE 之前已对 Key 施加 `self.k_norm`（head-dim RMSNorm），Key 模长已被抹平；而 `v_proj` 无归一化。
   - **代码实现**：`cache_ops.py` 的 `compute_value_norms_from_kv()` 直接读取 `past_kv` 中层（`L16–23`）Value L2 范数 `||V||_2`，送入 `detect_visual_sinks_mad()` 结合低外部显著性门控自动剔除无语义背景 Sink。若启用 `sink_mode="prune_kv"`，`compact_cache_and_spans()` 强制跳过下标 `0`（`<BOS>`）保护文本全局 Sink；Stage 4 重锚时利用 RoPE 群同态 $R(p_{\text{old}} + \Delta) = R(\Delta)R(p_{\text{old}})$ 直接旋转存储的 fp32 Key 快照，稀疏删减后仍严格保持原始 2D $(h, w)$ 相对网格。
3. **修正 3：零 LLM 短语清洗 + SigLIP-2 13-Tile 兜底 + 无框静默跳过**
   - `calibration.py` 的 `extract_visual_subqueries()` 先剥离 `"Wait, let me check..."` 口水词、选项尾巴与 LaTeX/算术表达式，**纯数学推理句直接返回 `[]`**，彻底避免在纯计算步骤调用外部模型或挂载废框。
   - `saliency.py` 默认使用 `grounding-dino-tiny` + `siglip2-base-patch16-384`（13 个多尺度重叠 Tile 单批前向计算精确对比相似度热图，彻底规避 Attention Pooling 维度不对齐报错）；当图表中无高置信框或框面积 `> 0.70` 时，`WriteGate` 安全拒绝入池并走纯视觉重锚分支。
4. **修正 4：句末干净落锚与原子级四元组 Context Reset**
   - `engine.py` 仅在 `is_sentence_boundary()`（换行或句末标点+空格，排除 `3.14` 等小数）且预测熵平稳（$z_t \le 0.5$）时刷新 `AnchorCheckpoint`。
   - 一旦有新 Crop 入池触发 Reset，`engine.py` 原子同步回滚 `(past_kv, span_tracker, cur_rope, generated_ids/pending_ids/annotated_parts)`，并立即执行 `verify_cache_span_invariant(past_kv, span_tracker)` 硬断言（要求 `cache_seq_len == span_tracker.total_len` 且全分区求和严格为 `1.0`），确保后续 APCD 盲态掩码不错位 1 个 Token。
5. **修正 5：专注 `Qwen3-VL` 3D M-RoPE 同态原地刷新（零 KV 膨胀对照 PRCR 追加）**
   - `cache_ops.py` 的 `reanchor_visual_runs_3d_mrope()` 复用 `naive/cache_utils.py` 的 fp32 3D M-RoPE 旋转算子，在“无新 Crop 的纯视觉遗忘”场景下对比零 KV 增量的 `inplace_mrope` 与重挂载式的 `stage4_prcr_append`。

---

## 3. 自校准无绝对常数公式（砍掉拍脑袋阈值）

| 原方案启发式阈值 | `feat/zyy` 自校准公式实现 | 参数来源与依据 |
| :--- | :--- | :--- |
| `tau_ent = 1.2` | **Warmup 中位数/MAD + 因果 EMA Z-Score**：前 $W=32$ 步估计 $\mu_0 = \text{median}(H_{1:W}),\;\sigma_0 = \max(1.4826\cdot\text{MAD}, 0.08)$；仅在非尖峰步用 EMA 更新 $(\mu_t, \sigma_t)$，当 $z_t = (H_t - \mu_t)/\sigma_t > z_{\text{trig}}$ 触发 | 样本内自归一化，消除题型/语言熵尺度漂移（$z_{\text{trig}}$ 可由 H1 校准集 ROC 导出） |
| `tau_stop = 0.30` | **相对收敛比 + VCD 单候选推导熵界**：$\bar{H}_{\text{recent}} \le \max\!\left(\gamma_{\text{stop}} \cdot \mu_0,\; H_2(p_*)\right)$，其中 $p_* = \frac{1}{1+\beta_{\text{apcd}}} \approx 0.9091 \Rightarrow H_2(p_*) \approx 0.3046\text{ nats}$ | 直接由 VCD 单候选无损短路数学界 $1/(1+\beta)$ 推导，无独立魔数 |
| `sink_drop_ratio = 0.05–0.10` | **Value 范数 MAD 离群准则**：在低显著性背景中剔除 $(\text{med}_V - \|V_i\|_2)/\text{MAD}_V > k_{\text{mad}}$（封顶 `0.25`） | 纯白背景自动多滤、高密度图表/OCR 自动少滤 |
| `APCD alpha, beta` | 直接固定 CVPR 2024 VCD 官方默认值 `apcd_alpha = 0.5, apcd_beta = 0.1` | 文献标准参数，**零调参** |

---

## 4. 环境依赖、需额外下载的模型与数据集接口

### 4.1 Python 环境
与 `Vision-Reasoning-is-all-your-need/requirements.txt` 完全一致（**无需新增任何 C++/CUDA 编译库**）：
- `Python 3.10+`（实测 `3.11 + CUDA 12.8`）
- `torch==2.8.0`, `transformers==4.57.1`, `accelerate==1.15.0`, `qwen-vl-utils==0.0.14`, `numpy`, `pandas`, `pyarrow`, `Pillow`, `scipy`, `matplotlib>=3.8`

### 4.2 需额外下载的外部模型（均置于 `$VREASON_ROOT/models/`）
无需下载原讨论中的 `SAM 3` 与 `Kimi-VL-A3B-Thinking`。除已有的 `Qwen3-VL-8B-Thinking` 与 `Qwen3-VL-8B-Instruct` 外，仅需额外下载以下 **2 个轻量化原生 HF 模型**（总计 ~2.2 GB，显存共 ~1.8 GB）：

```bash
# 如在大陆网络环境先执行：
export HF_ENDPOINT=https://hf-mirror.com
cd $VREASON_ROOT   # 或仓库根目录

# 1. 外部目标检测主模型 (~0.7 GB)
hf download IDEA-Research/grounding-dino-tiny --local-dir models/grounding-dino-tiny

# 2. 连续显著性热图兜底模型 (~1.5 GB)
hf download google/siglip2-base-patch16-384 --local-dir models/siglip2-base-patch16-384
```

> **离线计算节点提醒**：`grounding-dino-tiny` 内部文本编码器可能依赖 HF 缓存或内置 tokenizer 词表，若计算节点完全断网，请确认上述 `local-dir` 下载完整（`config.json` 与 `tokenizer*` 齐全），或先在联网登录节点运行一次 `--set runtime.smoke=true` 预热缓存。

### 4.3 锁定数据集接口（复用服务器已有数据集，零额外下载）
全部预设（`configs/savp/*.json`）严格对齐既有 `diag` / `naive` 三基准，并复用 [src/vreason/diagnostics/datasets.py](../../src/vreason/diagnostics/datasets.py)：

| 评测基准 | CLI 参数切换方式 | 评测样本区间 | 校准专用无重叠切片（H1） |
| :--- | :--- | :--- | :--- |
| **V\*Bench** (细粒度感知) | `--set diag.benchmark=vstar dataset.subset=VStarBench dataset.max_samples=191` | 全量 `191` 题 | （全量留作评测，不用作 H1 校准） |
| **HRBench-8K** (8K 高分) | `--set diag.benchmark=hrbench dataset.subset=HRBench8K diag.data_path=data/hrbench_splits/eval.tsv dataset.max_samples=160 diag.shuffle_samples=false savp.sample_offset=0` | 160 题 | 改用 `diag.data_path=data/hrbench_splits/dev.tsv dataset.max_samples=40 savp.sample_offset=0` |
| **MathVista\_MINI** (数学防误伤) | `--set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200` | `[0:200)` 共 `200` 题 | `savp.sample_offset=200 dataset.max_samples=60`（`[200:260)`，与评测集零重叠） |

> **防截断红线**：所有正式实验默认 `generation.max_new_tokens=8192`（遇 `EOS` 自动停止，简单题不会多算）。若汇总时发现基线或某条件 `Trunc (%) > 10%`，立即追加 `--set generation.max_new_tokens=16384` 重跑并在报告中注明。
