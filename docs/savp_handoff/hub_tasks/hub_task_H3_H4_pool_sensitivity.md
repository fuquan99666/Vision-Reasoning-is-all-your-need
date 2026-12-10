## 背景与假设

本实验整合**反启发式立论 H3（显著性与 Write Gate 五路证伪）**与 **H4（核心超参单变量平坦度扫描）**：
1. **H3 五路证伪（`configs/savp/exp_h3_write_gate.json`）**：固定自适应触发、Context Reset 与 APCD，对比 5 种入池来源：
   - `pool_grid`：四宫格 + 中心固定切块（排除“单纯多图多尺度放大红利”）；
   - `pool_random`：同面积分布随机裁块；
   - `pool_self_attn`：用 VLM 自身问句注意力替代外部模型（证明内部注意力受 Sink 污染劣于外部对齐模型）；
   - `pool_gdino_top1_nogate`：砍掉 `box_threshold` 与面积过滤，强行入池 Top-1（证明 `WriteGate` 在数学/图表题上的防误伤必要性）；
   - `pool_gdino_siglip`：完整 `Grounding DINO + SigLIP-2 + WriteGate`。
2. **H4 单变量 $\pm 50\%$ 平坦度敏感性扫描**：围绕冻结默认值对 `z_trig`、`gamma_stop`、`box_threshold`、`max_reflections`、`apcd_alpha` 做单变量宽区间扰动，验证存在宽平顶高原（Plateau）而非尖刺过拟合点。

## 执行信息

- **代码分支**：`Vision-Reasoning-is-all-your-need` 分支 `feat/zyy`
- **方法与配置**：`savp_cot` + `configs/savp/exp_h3_write_gate.json`（H3）、`configs/savp/stage4_full_ablation.json`（H4 单变量 `--set` 扫描）
- **模型**：`Qwen3-VL-8B-Thinking` + `grounding-dino-tiny` + `siglip2-base-patch16-384`
- **锁定基准**：`V*Bench` (191) + `HRBench-8K` (200) + `MathVista_MINI` (200)
- **详细操作手册**：`docs/savp_handoff/TODO_AND_STAGE_ROADMAP.md` & `docs/savp_handoff/REMOTE_AGENT_RUNBOOK.md`

## 标准执行命令

```bash
CALIB=results/s0_h1_fit/calibration_params.json

# 1. H3 五路显著性与 WriteGate 证伪
for i in 0 1 2 3; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h3_pool_vstar --gpu $i --shard-index $i --shard-count 4 \
    --config configs/savp/exp_h3_write_gate.json \
    --set savp.calibration_file=$CALIB runtime.resume=true &
done
wait
python -m vreason summarize savp --root results/h3_pool_vstar --plots

# 2. H4 单变量平坦度扫描（以 z_trig 与 box_threshold 为例，其余见 TODO_AND_STAGE_ROADMAP.md）
for z in 1.4 1.7 2.0 2.4 2.8; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h4_ztrig_${z}_vstar --gpu 0 \
    --config configs/savp/stage4_full_ablation.json \
    --set 'savp.conditions=["stage4_full"]' savp.z_trig=$z runtime.resume=true
  python -m vreason summarize savp --root results/h4_ztrig_${z}_vstar
done

for thr in 0.20 0.25 0.30 0.38 0.45; do
  python -m vreason run savp_cot --model Qwen3-VL-8B-Thinking \
    --output results/h4_boxthr_${thr}_vstar --gpu 0 \
    --config configs/savp/stage4_full_ablation.json \
    --set 'savp.conditions=["stage4_full"]' savp.box_threshold=$thr runtime.resume=true
  python -m vreason summarize savp --root results/h4_boxthr_${thr}_vstar
done
```

## 验收标准、数据记录与防截断提醒

1. **防截断红线**：预设 `generation.max_new_tokens=8192`（禁止调小）；若 `Trunc (%) > 10%` 升至 `16384`。
2. **H3 验收**：验证 `pool_gdino_siglip` 显著优于 `pool_grid`/`pool_random`/`pool_self_attn`，且在 `MathVista_MINI` 上相比 `pool_gdino_top1_nogate` 体现出 `WriteGate` 的低 `Harm` 保护作用。
3. **H4 验收**：汇总 5 组单变量准确率与耗时倍率曲线，确认宽参数区间内性能稳定高于 `baseline`。上传 `report/hub_upload/`（`< 10 MiB`）至本实验 `results/`。
