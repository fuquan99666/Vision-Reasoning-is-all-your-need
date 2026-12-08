# Qwen3-VL-8B-Thinking 诊断实验交接与执行指南（实验组 / Agent 版）

> **适用分支**：`feat/diagnostic-experiments`
> **目标模型**：`Qwen3-VL-8B-Thinking`
> **推荐核心基准（可按需自行替换）**：`V*Bench`（191，细粒度感知）+ `HRBench-8K`（200，高分辨率感知）+ `MathVista_MINI`（200，视觉数学对照）；**实验组可根据卡上现成数据自行修改评测集，但尽量参照 `191 + 200 + 200` 的规模与“感知 + 高分/空间 + 数学对照”配比来测**
> **数据与代码接口文档**：见 [DATASET_AND_OUTPUT_INTERFACE.md](./DATASET_AND_OUTPUT_INTERFACE.md)

---

## 1. 快速上手与环境检查（5 分钟）

### 1.1 拉取代码与安装可视化依赖

```bash
git checkout feat/diagnostic-experiments
pip install -e .
pip install matplotlib>=3.8   # 仅出图需要；其余依赖与原 requirements.txt 完全一致
python -m vreason check
python -m vreason list        # 应能看到 diag_perturb / diag_repeat / diag_inject 与分析器 diag
```

如果模型与数据放在服务器共享盘（如 `shared-data/`），无需拷贝，直接设置环境变量即可：

```bash
export VREASON_ROOT=/path/to/root_containing_models_data_results
```

### 1.2 推荐基准与自行切换评测集说明

> **数据集选择原则（重要）**：目前测试集未做硬性锁死，**实验组完全可以根据服务器现成数据或关注方向自行修改测试集**（通过 `--set diag.benchmark=tsv` 或 `jsonl` 加 `diag.data_path=...` 一键接入任意 VLMEvalKit TSV / Parquet / JSONL 数据集，如 `BLINK`、`MMVP`、`CV-Bench`、`MathVerse`、`MMMU-Pro` 等）。
> 但为了保证任务包 A / B / C 之间可横向对比且具备统计检验效力，**请尽量参照推荐的 `191 + 200 + 200` 配比与样本规模来测**（即约 200 题细粒度感知 + 约 200 题高分辨率/空间感知 + 约 200 题数学/学科推理对照；若替换了具体数据集，也建议保持每类 ~200 题并在汇报中注明实际使用的数据集与抽样方式）。

推荐三基准的默认自动搜索路径（也可以直接用 `--set diag.data_path=/绝对路径` 指定，无需挪文件）：

| `diag.benchmark` | 推荐默认路径（相对 `VREASON_ROOT/data/`） | 支持的原始格式 |
| :--- | :--- | :--- |
| `vstar` | `data/vstar/VStarBench.tsv` 或 `data/vstar/test_questions.jsonl`（同目录含图片子文件夹） | VLMEvalKit TSV / HF JSONL / Parquet |
| `hrbench` | `data/hrbench/HRBench8K.tsv` 或 `data/hrbench/HRBench4K.tsv` 或目录内 `.parquet` | VLMEvalKit TSV / HF Parquet |
| `mathvista_orig` | `data/visualswap_orig/MathVista_MINI.tsv`（已有 VisualSwap 原图 TSV，零额外下载） | VLMEvalKit TSV |
| `tsv` / `jsonl`（自定义替换） | 通过 `--set diag.data_path=/path/to/your_bench.tsv` 指定任意自定义数据集 | 任意 VLMEvalKit TSV / Parquet / JSONL |

**自行切换其他数据集的示例**（例如改测 `MMVP.tsv` 或自定义 `my_bench.jsonl`）：

```bash
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_mmvp --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set diag.benchmark=tsv diag.data_path=/path/to/MMVP.tsv dataset.max_samples=200 diag.shuffle_samples=true
```

### 1.3 必跑：2 分钟单卡冒烟测试（Smoke Test）

**在启动任何全量实验前，请先跑完下面 4 行冒烟测试**（每项仅跑 2 题 × 64 tokens，验证模型加载、MRoPE、DeepStack、周期注入、注意力采集和 PNG 出图全链路无误）：

```bash
MODEL=Qwen3-VL-8B-Thinking

python -m vreason run diag_perturb --model $MODEL --output results/smoke_a --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json --set runtime.smoke=true

python -m vreason run diag_repeat  --model $MODEL --output results/smoke_b --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json --set runtime.smoke=true

python -m vreason run diag_inject  --model $MODEL --output results/smoke_c --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json --set runtime.smoke=true

python -m vreason summarize diag --root results/smoke_c --plots
```

冒烟通过标准：
1. 无报错退出；
2. 终端打印的表格末尾显示 `Attention partition normalization check: PASS (max |sum - 1.0| < 0.02)`；
3. `results/smoke_c/report/figures/` 中生成了 PNG 图表，`results/smoke_c/report/hub_upload/MANIFEST.txt` 已生成。

---

## 2. 三个 Hub 任务包的标准运行命令

### 任务包 A：视觉依赖与遮挡鲁棒性（实验 2 + 3 + 9）

测试条件：`clean`, `no_image`, `gaussian_noise`, `random_mask_30`, `saliency_mask_30`, `low_saliency_mask_30`, `random_mask_50`, `saliency_mask_50`。

```bash
# 1) V*Bench 全量 (191 题)
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_vstar --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json

# 2) HRBench-8K (建议先跑 200 题分层/打乱抽样；如需全量 800 题去掉 max_samples)
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_hrbench --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K dataset.max_samples=200 \
        diag.shuffle_samples=true

# 3) MathVista_MINI 对照集 (前 200 题；预设已使用 max_new_tokens=8192 防截断)
python -m vreason run diag_perturb --model Qwen3-VL-8B-Thinking \
  --output results/diag_a_mathvista --gpu 0 \
  --config configs/diag/exp_a_perturb_occlusion.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200
```

### 任务包 B：输入端重复视觉 Embedding（实验 4 + 9）

测试条件：`repeat_1`, `repeat_2`, `repeat_3`, `repeat_5`（默认预设 `max_pixels=2097152` 以防 5 份高分图 OOM）。

```bash
python -m vreason run diag_repeat --model Qwen3-VL-8B-Thinking \
  --output results/diag_b_vstar --gpu 0 \
  --config configs/diag/exp_b_repeat_image.json
```

> 切换到 `hrbench` / `mathvista_orig` 时同任务包 A 传 `--set diag.benchmark=... dataset.max_samples=200`。

### 任务包 C：推理中周期性注入与严格随机对照（实验 5 + 6 + 7 + 8 + 9）

测试条件：`baseline`, `periodic_text`, `periodic_vision`, `periodic_vision_text`, `periodic_random_gaussian`, `periodic_random_tokens`。

```bash
python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
  --output results/diag_c_vstar --gpu 0 \
  --config configs/diag/exp_c_periodic_inject.json
```

### 多卡并行与断点续跑（重要）

所有三个方法均原生支持**同目录无冲突多卡分片**与**断点续跑**：

```bash
# 例：4 张卡并行跑任务包 C（指向完全相同的 --output 目录，自动写 records_shard0of4.jsonl 等）
for i in 0 1 2 3; do
  python -m vreason run diag_inject --model Qwen3-VL-8B-Thinking \
    --output results/diag_c_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/diag/exp_c_periodic_inject.json --set runtime.resume=true &
done
wait

# 一行命令自动合并 4 个 shard、去重、统计并出图！
python -m vreason summarize diag --root results/diag_c_vstar --plots
```

---

## 3. 可调整超参数清单（Tunable Hyperparameters）

所有参数均可通过 JSON 配置文件或 `--set <section>.<key>=<value>` 覆盖（无需改代码）。

### 3.1 算力与防 OOM / 防截断相关（实验组可按显卡显存直接调）

> **⚠️ 防截断重要提醒（必读）**：
> 历史本地实测（L1 / L7）表明，`Qwen3-VL-8B-Thinking` 的思维链经常超过 2048 tokens，过小上限会导致 **15%–26% 的假性错误（答案尚未输出就被截断）**，尤其在“无图/噪声/遮挡怀疑”或“周期性注入”场景下更容易拉长思考。
> 因此 3 套预设配置已统一设置 `generation.max_new_tokens=8192`（简单题遇到 `EOS` 会提前结束，不会浪费额外算力）。**请勿随意把 `max_new_tokens` 调小（例如改回 2048）**；若跑完发现 `summary_table.md` 中基线的 `Trunc (%) > 10%`（如高难数学题），请反过来进一步放宽至 `16384` 并向算法组同步！

| 参数路径 | 默认值 | 含义 | 何时需要调 & 推荐范围 |
| :--- | :---: | :--- | :--- |
| `generation.max_pixels` | A/C: `4194304` (4M)<br>B: `2097152` (2M) | 单张图最大像素上限 | **显存不够/OOM 时首选调低**（如 `1048576` 或 `2097152`）；80GB H200 跑 HRBench-8K 可调高至 `8388608` |
| `generation.max_new_tokens` | **`8192`** | 最大生成长度 | **请勿轻易调小！** 若 `Trunc (%) > 10%` 可调高至 `16384`；仅在 24GB 小显存卡出现极端长循环 OOM 时才考虑退至 `4096` 并注明 |
| `dataset.max_samples` | `191` / `200` | 评测样本上限 | Pilot 快速验证可设为 `30` 或 `50`；全量设为 `null` |
| `diag.attn_every` | `32` | 注意力采样步频（仅采样步开 eager；注入前后 ±2 步仍强制逐帧采样） | 速度偏慢可放宽到 `64`；想看极细曲线可缩到 `16` |
| `diag.save_spatial_maps` | `true` | 是否保存 2D 空间注意力 `.npz` | 仅跑大规模超参扫描时可设为 `false` 省磁盘 |
| `diag.save_visual_samples` | `12` | 保存多少条样本的原图/遮挡图 PNG | 报告只需典型样例，`12`~`20` 足够 |

### 3.2 实验机制与算法超参（建议先由算法组定标，再由实验组做消融扫描）

| 参数路径 | 默认值 | 含义 | 推荐消融/扫描范围 |
| :--- | :---: | :--- | :--- |
| `diag.inject_interval` | **`512`** | 周期注入间隔（生成 token 数） | 默认每 **`512`** token 触发一次；可按需消融 `256` / `512` / `1024` |
| `diag.inject_on_think_end_if_none` | **`true`** | **兜底回看开关**：若思考在未满 `inject_interval`（512）token 前就准备输出 `</think>`，则在 `</think>` 进入 KV Cache 前拦截并注入一次回看 | 保证短思考题也会经历至少 1 次回看；对比实验可设 `false` |
| `diag.max_injections` | `4` | 单题最大注入次数 | `2`, `4`, `6`（避免长链无限注入导致爆显存） |
| `diag.inject_prompt` | `"\nWait, let me check the image again.\n"` | 实验 5 & 7 注入的反思提示词 | 可对比更强指令如 `"\nLet me carefully re-examine the image details.\n"` |
| `diag.vision_text_order` | `"vision_first"` | 实验 7 图文注入先后顺序 | `"vision_first"`（默认，承接 L5 结论）vs `"text_first"` |
| `diag.inject_before_think_end_only` | `true` | 是否只在 `</think>` 之前触发注入 | 建议保持 `true`，防止破坏最终答案格式 |
| `diag.random_embed_scale` | `1.0` | 实验 8 高斯噪声 embedding 标准差倍率 | `1.0`（严格匹配真实 vision embed 统计量）；可测 `0.5`, `2.0` |
| `diag.random_embed_deepstack` | `false` | 实验 8 是否同步注入随机 DeepStack 扰动 | 消融 DeepStack 通道本身的影响时可设 `true` |
| `diag.random_embed_3d_pos` | `false` | 实验 8 是否模拟图像 3D MRoPE 位置跨度 | 排除“位置跨度压缩”混淆变量时可设 `true` |
| `diag.saliency_method` | `"self_attn"` | 实验 3 显著性来源 | `"self_attn"`（默认，Qwen3-VL 自身问句条件注意力）vs `"edge"`（梯度/对比度能量） |
| `diag.mask_fill` | `"mean"` | 遮挡块填充颜色 | `"mean"`（默认图像均值灰）vs `"zero"`（纯黑）vs `"gaussian"`（局部噪点） |
| `diag.noise_mode` | `"standard"` | 实验 2 噪声图分布 | `"standard"`（$\mathcal{N}(127.5, 50^2)$）vs `"matched"`（匹配原图各通道均值方差） |
| `diag.shallow_layers` / `mid_layers` / `deep_layers` | `(2,3,4,5)` / `(16,17,18,19)` / `(30,31,32,33)` | 实验 9 浅/中/深三段监控层（Qwen3-VL-8B 共 36 层） | 一般无需改动；如需更宽范围可按层号列表覆写 |

---

## 4. 算法组启动节奏 vs 实验组放量节奏

为了避免盲目在 3 个数据集上跑完大批量实验后才发现超参（尤其是注入间隔或分辨率上限）不合适，建议按**“两阶段启动”**推进：

### 阶段 1：算法组先导定标（Pilot Gate，单卡约 30–60 分钟）
建议算法组先在 **`V*Bench` 前 40 题** 上快速跑以下 3 个定标检查并看图确认：
1. **双触发回看机制核验（实验 5–8）**：默认规则为**每 `512` tokens 触发一次，或思考未满 `512` tokens 即将结束（`</think>`）时拦截触发一次兜底回看**。通过 `summary_table.md` 的 `Lookbacks (int / pre-think)` 与 `lookback_aligned_attention.png`，确认长题与短题均清晰触发了回看，并评估是否需要额外加测 `inject_interval=256`。
2. **实验 7 顺序与实验 8 对照检查**：在 `periodic_vision_text` 中对比 `vision_first` vs `text_first`，并确认 `periodic_random_gaussian` 不会导致模型输出崩溃乱码（若乱码，调小 `random_embed_scale=0.5`）。
3. **遮挡显著性肉眼抽查（实验 3）**：打开 `report/figures/spatial_overlays/`，确认 `saliency_mask_30` 确实遮到了问题目标物体，而非背景角落（对几何/白底黑线图如 `MathVista`，同步抽查 `self_attn` vs `edge` 哪个定位更准）。

### 阶段 2：实验组并行放量（Hub 任务包 A / B / C）
阶段 1 定标参数确认后，在 `vthub` 上分发 **3 个独立任务包**，由实验组同学并行认领（数据集可按服务器现成资源自行替换/增补，尽量保持 `191 + 200 + 200` 的三类配比与样本量，并在上传结果时写明实际数据集）：
- **任务包 A**：`diag_perturb`（推荐参照 `V*Bench` 191 + `HRBench-8K` 200 + `MathVista_MINI` 200）
- **任务包 B**：`diag_repeat`（推荐参照 `V*Bench` 191 + `HRBench-8K` 200 + `MathVista_MINI` 200）
- **任务包 C**：`diag_inject`（按阶段 1 定标的 `inject_interval`，推荐参照 `V*Bench` 191 + `HRBench-8K` 200 + `MathVista_MINI` 200）

---

## 5. 跑完后如何找结果、图表与上传 Hub

每次跑完推理并运行：

```bash
python -m vreason summarize diag --root results/<你的输出目录> --plots
```

所有结果均集中在固定位置 `results/<你的输出目录>/report/`，一目了然：

```text
results/<你的输出目录>/
├── records.jsonl                     # [大文件 -> 存 shared-data/] 全量原始记录
├── spatial_maps/*.npz                # [大文件 -> 存 shared-data/] 2D 空间注意力 float16 压缩矩阵
├── samples/*.png                     # 前 12 条样本的原图/噪声/遮挡预览
└── report/                           # <=== 所有汇报材料都在这里！
    ├── summary_table.md              # 准确率、ΔAcc、McNemar p、截断率、异常感知率、浅/中/深注意力表
    ├── summary.json                  # 同上指标的机器可读 JSON
    ├── cases_review.md               # 自动精选的典型 CoT（硬编幻觉 / 察觉异常 / 救回 / 伤害样例）
    ├── figures/
    │   ├── accuracy_and_length.png           # 各条件准确率、长度与异常感知率柱状图
    │   ├── image_attention_by_condition.png  # 浅/中/深层总图像注意力跨条件对比曲线（标出 interval / pre-</think> 回看竖线）
    │   ├── attention_region_evolution.png    # 各语义区域随步数演变曲线（红虚线=512t周期回看，紫点划线=pre-</think>兜底回看）
    │   ├── lookback_aligned_attention.png    # (仅任务包 C) 按精确回看点 Δstep=0 对齐的浅/中/深层图像注意力瞬时跃升与衰减曲线
    │   ├── attention_region_stacked_bar.png  # 浅/中/深层各语义区域平均占比 100% 堆叠柱状图
    │   ├── repeat_copy_attention.png         # (仅实验 4) 重复图 Copy 1..K 各自注意力柱状图
    │   └── spatial_overlays/*.png            # 浅/中/深层 2D 空间注意力还原叠加到原图（自动优先展示回看前后帧并标注 pre-LB / POST-LB）
    └── hub_upload/                   # <=== 自动筛选且保证 < 10 MiB，可直接用 expctl.py upload 上传！
        ├── MANIFEST.txt              # 内含可直接复制执行的 expctl.py upload 逐行命令
        ├── summary.json
        ├── summary_table.md
        ├── cases_review.md
        └── *.png
```

### 结果验收自检清单（上传 Hub 前核对 4 项）
1. `summary_table.md` 底部 `Attention partition normalization check: PASS`（误差 `< 0.02`）。
2. 各条件样本数 `n` 一致且无大面积 `[error]` 跳过（日志中错误率 `< 2%`）。
3. **重点核查截断率 `Trunc (%)`**：预设 `max_new_tokens=8192` 下，基线截断率通常应 `< 10%`；若仍出现 `Trunc (%) > 10%`（或大量样本因未闭合 `</think>` 导致 `unparsed`），请务必告知算法组评估是否升至 `16384` 重测，避免把截断错误混入结论。
4. 仅把 `report/hub_upload/` 内的小文件（总计 `< 10 MiB`）通过 `expctl.py upload` 上传到 Hub；原始 `records*.jsonl` 与 `spatial_maps/` 留存服务器 `shared-data/` 并在说明中登记路径。

---

## 6. 可直接复制给实验组 Agent 的执行 Prompt

> 将下方代码块中的 `<EXP_ID>`、`<TASK_PACK>`（`A`/`B`/`C`）、`<BENCHMARK>` 和 `<GPU_IDS>` 替换后，即可直接发给实验组同学或其 Coding Agent 执行。

```text
你是本课题实验组的自动化实验执行 Agent。请按以下规范在当前 GPU 服务器上完成诊断实验并产出可视化报告与 Hub 上传包。

【任务信息】
- 仓库分支：feat/diagnostic-experiments（位于 Vision-Reasoning-is-all-your-need）
- Hub 实验 ID：<EXP_ID>
- 任务包：<TASK_PACK>（A=diag_perturb / B=diag_repeat / C=diag_inject）
- 目标模型：Qwen3-VL-8B-Thinking
- 目标基准：<BENCHMARK>（推荐参照 V*Bench 191 + HRBench-8K 200 + MathVista_MINI 200；如服务器无对应数据可自行通过 diag.benchmark=tsv|jsonl 和 diag.data_path 替换为同类基准并尽量保持约 200 题规模），数据路径：<DATA_PATH_OR_AUTO>
- 可用 GPU：<GPU_IDS>（例如 0 或 0,1,2,3）
- 输出目录：results/<EXP_ID>_<BENCHMARK>

【必须遵守的操作流程与红线】
1. 禁止修改 `src/vreason/` 下的核心算法、引擎与评测逻辑代码；所有参数调整仅通过 `--config` 和 `--set` 完成。
2. 先运行 `python -m vreason check` 和 `python -m vreason list` 检查环境（若缺 matplotlib 则安装 `pip install matplotlib`）。
3. 必须先用 `--set runtime.smoke=true` 跑一次 2 题冒烟测试，并运行 `python -m vreason summarize diag --root <smoke_dir> --plots`，确认无报错且 `Attention partition normalization check: PASS` 后再启动正式实验。
4. 正式实验请使用多卡分片（若多卡：`--shard-index i --shard-count N` 指向同一个 `--output` 目录）并始终加上 `--set runtime.resume=true` 以便断线续跑。
5. 防截断与防 OOM 规则：预设已将 `generation.max_new_tokens` 设为 `8192`（简单题遇 EOS 会提前停止），**禁止私自把 `max_new_tokens` 调小（如改回 2048）以免造成大量被截断答案**。若遇到 CUDA OOM，仅允许依次调整：`--set generation.max_pixels=2097152`（或 `1048576`）或放宽 `diag.attn_every=64`，并在最终汇报中明确写明改动了哪个参数。若跑完后发现 `summary_table.md` 中基线 `Trunc (%) > 10%`，需在汇报中醒目标注并建议是否提至 `16384`。若出现代码级 traceback，保留完整日志停止并反馈给算法开发组，不要私自魔改核心代码。
6. 全部 shard 结束后，运行：
   `python -m vreason summarize diag --root <output_dir> --plots`
   检查 `<output_dir>/report/summary_table.md`、`<output_dir>/report/cases_review.md`、`<output_dir>/report/figures/` 与 `<output_dir>/report/hub_upload/MANIFEST.txt`。
7. 验收通过后，参考 `hub_upload/MANIFEST.txt` 使用 `expctl.py upload` 上传 `< 10 MiB` 报告与核心图至 Hub（大文件 `records*.jsonl` 与 `spatial_maps/` 保留在服务器 `shared-data/`），并将 `summary_table.md` 的核心结论与观察到的异常回复给我。
```
