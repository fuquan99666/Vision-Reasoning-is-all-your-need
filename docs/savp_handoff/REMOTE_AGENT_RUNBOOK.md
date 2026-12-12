# SAVP-CoT 远程 GPU 服务器 / Agent 一键执行手册

> **HRBench 更新** 首次运行请在仓库根目录执行 `python -m vreason.diagnostics.hrbench`。在 `data/hrbench_splits/` 中使用 `dev.tsv` 40 题校准，`pilot10.tsv` 和 `pilot30.tsv` 是其子集。冻结参数后仅用 `eval.tsv` 160 题评测。显式设置 `diag.data_path`，保持 `savp.sample_offset=0`。下文偏移 200 的校准方法仅适用于 MathVista。

本文档提供在 GPU 服务器上从环境安装、模型下载、冒烟验证到 **Stage 0–4 + H1–H5 全量实验** 的可直接复制命令，以及可直接派发给远程 GPU Agent 的执行 Prompt。

---

## 1. 环境准备与模型下载（仅首次执行）

```bash
cd /path/to/Vision-Reasoning-is-all-your-need
git fetch origin
git checkout feat/zyy

pip install -e .
pip install matplotlib>=3.8

# 若模型与数据位于共享目录，请先设置 VREASON_ROOT（该目录下包含 models/ data/ results/）
export VREASON_ROOT=/path/to/shared_root
# 如在大陆网络下载 HF 模型，请取消下一行注释：
# export HF_ENDPOINT=https://hf-mirror.com

# 下载两枚轻量级外部视觉显著性模型（无需下载 SAM 或 Kimi）
hf download IDEA-Research/grounding-dino-tiny --local-dir $VREASON_ROOT/models/grounding-dino-tiny
hf download google/siglip2-base-patch16-384 --local-dir $VREASON_ROOT/models/siglip2-base-patch16-384

# 自检注册表与本地数据路径
python -m vreason check
python -m vreason list    # 确认包含 savp_cot, savp_calib 与 Analysis: savp
python -m pytest tests/test_savp.py -v
```

---

## 2. 一键 2 分钟冒烟测试（必跑，2 题 × 64 tokens）

```bash
MODEL=Qwen3-VL-8B-Thinking

# 1) 测试离线零外模通路（grid 模式，验证引擎/早停/Reset/APCD/3D-MRoPE 无报错）
python -m vreason run savp_cot --model $MODEL --output results/smoke_savp_grid --gpu 0 \
  --config configs/savp/stage4_full_ablation.json \
  --set runtime.smoke=true savp.saliency_backend=grid
python -m vreason summarize savp --root results/smoke_savp_grid --plots

# 2) 测试真实外部模型通路（Grounding DINO + SigLIP-2）
python -m vreason run savp_calib --model $MODEL --output results/smoke_savp_calib --gpu 0 \
  --config configs/savp/stage0_saliency_check.json --set runtime.smoke=true
python -m vreason run savp_cot --model $MODEL --output results/smoke_savp_real --gpu 0 \
  --config configs/savp/stage4_full_ablation.json --set runtime.smoke=true
python -m vreason summarize savp --root results/smoke_savp_real --plots
```

冒烟通过标准：
1. 零 Traceback 退出；
2. `report/summary_table.md` 底部显示 `Attention partition normalization check: PASS`；
3. `report/savp_metrics_table.md` 与 `report/hub_upload/MANIFEST.txt` 正常生成。

---

## 3. 分阶段全量命令模板（支持 4 卡并行 + 断点续跑）

> **三基准切换后缀速查**（将下方 `<BENCH_OVERRIDES>` 替换为对应行即可）：
> - **V\*Bench (191)**：默认即 `vstar`，无需追加（或显式 `--set diag.benchmark=vstar dataset.subset=VStarBench dataset.max_samples=191`）
> - **HRBench-8K (160)**：`--set diag.benchmark=hrbench dataset.subset=HRBench8K diag.data_path=data/hrbench_splits/eval.tsv dataset.max_samples=160 diag.shuffle_samples=false savp.sample_offset=0`
> - **MathVista\_MINI (200)**：`--set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI dataset.max_samples=200`
>
> **30 题 Pilot 零浪费技巧**：先加 `dataset.max_samples=30 runtime.resume=true` 跑完看表，确认参数无需调整后，恢复 `max_samples=191/200` 并保持 `runtime.resume=true` 续跑，前 30 题自动跳过复用！
> **防截断红线**：若 `Trunc (%) > 10%`，追加 `generation.max_new_tokens=16384`。

### Stage 0：外部显著性体检 + H1 校准集定标（`[200:260)` 无重叠切片）

```bash
# 0A. 三基准各抽 30 题做外部检测器画框体检（不加载 Qwen3-VL，极快）
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_vstar --gpu 0 \
  --config configs/savp/stage0_saliency_check.json
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_hrbench --gpu 0 \
  --config configs/savp/stage0_saliency_check.json \
  --set diag.benchmark=hrbench dataset.subset=HRBench8K diag.data_path=data/hrbench_splits/pilot30.tsv diag.shuffle_samples=false
python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_sal_mathvista --gpu 0 \
  --config configs/savp/stage0_saliency_check.json \
  --set diag.benchmark=mathvista_orig dataset.subset=MathVista_MINI

# 0B. 在零重叠校准切片 [200:260) 上跑 Thinking (以及可选 Instruct) 基线，并用 savp_calib 拟合冻结阈值
python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking --output results/s0_calib_think_mv --gpu 0 \
  --config configs/savp/stage0_calib_split.json --set runtime.resume=true
python -m vreason run savp_cot --model Qwen3-VL-8B-Instruct --output results/s0_calib_inst_mv --gpu 0 \
  --config configs/savp/stage0_calib_split.json --set runtime.resume=true

python -m vreason run savp_calib --model Qwen3-VL-8B-Thinking --output results/s0_h1_fit --gpu 0 \
  --set savp.calib_mode=fit_thresholds \
        savp.calib_thinking_records=results/s0_calib_think_mv \
        savp.calib_instruct_records=results/s0_calib_inst_mv
# 产出：results/s0_h1_fit/calibration_params.json 与 calibration_report.md
```

### Stage 1 ~ Stage 4（以 4 卡并行 + `V*Bench` 为例，其它两基准按速查替换）

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# --- Stage 1: 纯解码控制（早停 + 终答 APCD） ---
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s1_ctrl_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage1_decode_ctrl.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s1_ctrl_vstar --plots

# --- Stage 2: 静态 Pre-CoT 视觉池 + Stage 1 ---
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s2_static_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage2_static_pool.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s2_static_vstar --plots

# --- Stage 3: 动态监听扩池 (3a 无重置 vs 3b Context Reset) ---
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s3_dyn_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage3_dynamic_pool.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s3_dyn_vstar --plots

# --- Stage 4: 完整消融（Value-Sink + 3D M-RoPE 原地重锚 vs PRCR 追加） ---
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/s4_full_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/stage4_full_ablation.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/s4_full_vstar --plots
```

### H2 / H3 / H4 去启发式实验与 Instruct 对照

```bash
# H2: 触发门控五路证伪（含等预算随机 trig_random_matched & 去词表 trig_entropy_only）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h2_trig_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/exp_h2_trigger_gate.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/h2_trig_vstar --plots

# H3: 显著性与 Write Gate 五路证伪（grid / random / self_attn / top1_nogate / gdino_siglip）
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h3_pool_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/exp_h3_write_gate.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/h3_pool_vstar --plots

# H4: 单变量平坦度扫描示例（以 z_trig 为例，在 V*Bench 上仅跑 stage4_full 条件）
for z in 1.4 1.7 2.0 2.4 2.8; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h4_ztrig_${z}_vstar --gpu 0 \
    --config configs/savp/stage4_full_ablation.json \
    --set 'savp.conditions=["stage4_full"]' savp.z_trig=$z runtime.resume=true
  python -m vreason summarize savp --root results/h4_ztrig_${z}_vstar
done

# H5 参考对照: 同底座 Qwen3-VL-8B-Instruct 原生基线（仅跑 baseline 条件）
python -m vreason run savp_cot --model Qwen3-VL-8B-Instruct \
  --output results/h5_instruct_vstar --gpu 0 \
  --config configs/savp/stage1_decode_ctrl.json \
  --set 'savp.conditions=["baseline"]' runtime.resume=true
python -m vreason summarize savp --root results/h5_instruct_vstar
```

---

## 4. 可直接复制给远程 GPU Agent 的执行 Prompt

```text
你是本课题实验组的自动化 GPU 实验执行 Agent。请在当前 GPU 服务器上基于 Vision-Reasoning-is-all-your-need 仓库的 feat/zyy 分支，严格按照分阶段计划执行 SAVP-CoT 实验并输出汇报材料。

【任务总览】
- 仓库与分支：Vision-Reasoning-is-all-your-need，分支 feat/zyy
- 核心参考文档（执行前必读）：
  1. docs/savp_handoff/README.md
  2. docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md
  3. docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md
- 目标模型：Qwen3-VL-8B-Thinking（及 Qwen3-VL-8B-Instruct 基线对照）
- 外部检测模型：IDEA-Research/grounding-dino-tiny 与 google/siglip2-base-patch16-384（放于 $VREASON_ROOT/models/）
- 锁定基准：V*Bench (191) + HRBench-8K (160) + MathVista_MINI (200)；校准集使用 savp.sample_offset=200 dataset.max_samples=60
- 可用 GPU：<GPU_IDS>（如 0 或 0,1,2,3）

【必须遵守的操作规范与红线】
1. 禁止私自修改 src/vreason/ 下的算法、引擎与评测逻辑代码；所有条件与参数微调仅通过 --config 与 --set 完成。如遇代码级 traceback，保留完整日志并立即停止向我汇报。
2. 先执行模型检查与单测：python -m vreason check、python -m vreason list、python -m pytest tests/test_savp.py -v。
3. 必须先跑完 2 题冒烟测试（--set runtime.smoke=true），确认 report/summary_table.md 显示 Attention partition normalization check: PASS 且 report/savp_metrics_table.md 生成正常。
4. 严格遵循 Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 -> H2/H3 顺序推进，禁止跳过前置阶段直接跑全量：
   - Stage 0 完成后汇报 saliency_check_summary.md 与 calibration_params.json；
   - 每个后续阶段先在首个基准跑 30 题 Pilot（--set dataset.max_samples=30 runtime.resume=true）并执行 python -m vreason summarize savp --root <out_dir> --plots，向我汇报 summary_table.md、savp_metrics_table.md（重点看 Acc、Trunc (%)、Lat Ratio <= 1.20x、Early-Stop (%)、Resets）后再去掉 max_samples=30 续跑三基准全量。
5. 防截断红线：禁止将 generation.max_new_tokens 从 8192 调小；若发现任何条件 Trunc (%) > 10%，立即调高至 16384（--set generation.max_new_tokens=16384）并在汇报中注明。若遇 CUDA OOM，优先调低 generation.max_pixels=2097152 或放宽 diag.attn_every=64 并注明。
6. 每完成一个阶段，执行 python -m vreason summarize savp --root <out_dir> --plots，整理 report/hub_upload/（< 10 MiB）与核心表格数字回复给我，等待指令或按计划推进下一阶段。
```
