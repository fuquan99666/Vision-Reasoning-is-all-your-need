# Phase 1.5 视觉证据挂载门控

## 结论

只用了 pilot24 和 dev_extra21 共 45 道开发题。原图答对 37 题，Full 答对 40 题，保守联合门控答对 41 题。保留 Full 救回的 4、23、62、181 号，消除唯一观察到的 81 号误伤。保守门控比 Full 少挂 9 张图，少用 3053 个局部视觉 token，输出少 29 个 token。建议保留 Full 对照，继续用保守配置做开发。

**这是一轮已知失败样本上的探索性调参。** 81 号旗帜题的错误在设计前已知，0.35 是查看开发结果后选取的工作点。Full 对比门控仅 1 题得分变化，双侧精确 McNemar p=1。门控对原图提高 8.89 个百分点，p=0.125。没有独立验证泛化能力。未读取或运行 146 题留出集。

## 门控怎么做决定

[实现](../../src/vreason/savp/evidence_gate.py) 接在 Full 选框及已有密度门槛之后，随机平移之前。只接收检索提案、几何预算和题干解析结果。没有新增模型、训练步骤、选项、题号规则或生成时探测。拒绝时仅输入原图，不换候选。候选缓存的格式版本升至 2，分别保存原有两次相似度，切换门槛可共用候选。默认全局配置保持关闭，新 [45 题配置](../../configs/savp/phase15_dev45.json) 启用保守联合门控。

1. **可靠性**。每个目标只要有一个支持信号就通过。保守工作点取 DINO 分数 ≥ 0.35、核心框与实体的 SigLIP 相似度 ≥ 0.08、扩展框与带限定词目标的相似度 ≥ 0.08。关系题要求两个目标分别通过。热图峰值 z 分数不能充当检测分。单独热图兜底没有这三项支持时拒绝。相似度依赖模型和文本，不能解释为概率。
2. **额外信息量**。用目标框归一化面积乘以原图视觉 token 数估计该目标占多少 token。普通颜色题目标达到 4 个，或关系题两个目标都达到 4 个时，可省去局部图。关系联合框密度增益小于 4 倍也回退。该规则只是一种近似，不能证明模型已看清。姿态、材质、载体内容和 OCR 没有直接套用颜色题的面积门槛。
3. **计算边界**。门控发生在定位完成后，节省第二张图的视觉编码和后续上下文开销。DINO 与 SigLIP 检索成本依然存在。保留 Full 的检索策略，本轮没有同时切换 Adaptive。

### 关键案例

| 样本 | DINO | 核心框 | 扩展框 | 处理及原因 |
|---|---:|---:|---:|---|
| [81 旗帜](../../results/savp_phase15/full/previews/VStarBench_81_crop.png) | 0.330 | 0.070 | 0.076 | 三项都弱，回退原图，C 改为 A |
| [62 摩托车](../../results/savp_phase15/full/previews/VStarBench_62_crop.png) | 0.380 | 0.048 | 0.093 | 平均值约 0.070，扩展框提供支持，保留救回 |
| [20 铲子](../../results/savp_phase15/full/previews/VStarBench_20_crop.png) | 0.316 | 0.080 | 0.116 | DINO 较弱，扩展框支持，仍挂载 |
| [1 簸箕](../../results/savp_phase15/full/previews/VStarBench_1_crop.png) | 0.387 | 0.154 | 0.142 | 定位可靠，原图估计占 14.8 个 token，省去裁剪后仍答对 |
| [15 行李箱](../../results/savp_phase15/full/previews/VStarBench_15_crop.png) | 0.403 | 0.079 | 0.079 | 两种输入都错。0.50 门槛拒绝后输出从 83 增到 396 个 token，0.35 保留该框。耗时下降不等于误检修复 |

## 消融结果

每组都包含 45 题，救回和误伤均相对原图。单独检测、单独语义、均值联合和双视图对照先使用检测门槛 0.50、语义门槛 0.08。双视图检查任一视图，均值联合使用原先的平均分。

| 策略 | 答对 | 救回 / 误伤 | 挂载数 | 新增视觉 token | 生成 token |
|---|---:|---:|---:|---:|---:|
| 原图 | 37 | 0 / 0 | 0 | 0 | 6272 |
| Full | 40 | 4 / 1 | 38 | 7763 | 4587 |
| 仅检测分 | 39 | 2 / 0 | 18 | 4268 | 6213 |
| 仅语义均值 | 40 | 3 / 0 | 33 | 7139 | 5494 |
| 检测或语义均值 | 40 | 3 / 0 | 34 | 7403 | 5510 |
| 检测或任一视图 | 41 | 4 / 0 | 35 | 7467 | 4871 |
| 仅额外信息量 | 40 | 4 / 1 | 30 | 4774 | 4589 |
| 双视图联合，0.50 | 41 | 4 / 0 | 28 | 4646 | 4871 |
| 保守联合，0.35 | 41 | 4 / 0 | 29 | 4710 | 4558 |

保守联合的 pilot24 为 22/24，dev_extra21 为 19/21。相较 Full，6 题因全局覆盖面积回退，2 题因关系框增益不足回退，1 题因证据弱回退。原有 7 题回退不变。若在 Full 的 38 次挂载中均匀随机保留 29 次，按已有配对结果计算期望答对 39.29 题，期望局部 token 为 5924。这个参照仅匹配挂载数。

在 5 个检测门槛 × 6 个语义门槛的网格里，10 组达到 41/45。检测门槛 0.30 或语义门槛 ≤ 0.07 都会放行 81。检测门槛 ≥ 0.40 且语义门槛 ≥ 0.10 时会损失原有救回。开发题不支持宣布唯一最优阈值。

## 验证与计时

45 题重新运行 Full 检索。使用原有原图和 Full 的真实 greedy 输出逐题回放，校验题干、选项、金标、框、输出尺寸、视觉 token 与回退输出。没有将重复使用的记录计成独立生成。对 0.50 改变的 10 题，两种输入都在 GPU 上重新生成。对 0.35 改变的 9 题，交换顺序再各跑一次。共 38 次正式生成，逐条核对生成全文和得分。模型为 Qwen3-VL-8B-Thinking，输出上限 2048，预热后计时。

| 同一批改变输入的 9 题，两轮均值 | Full | 保守联合 |
|---|---:|---:|
| 视觉编码 | 568 ms | 538 ms |
| 含视觉编码的 prefill | 1302 ms | 1214 ms |
| 输入准备到生成结束 | 3.629 s | 3.415 s |

9 题计时下降约 5.9%，不含检索和模型加载。没有测量 45 题整体端到端加速。整个开发集的局部 token 减少 39.3%，计入原图后视觉 token 从 157354 降到 154301，减少 1.94%。0.50 的 10 题单轮平均耗时反而从 3.656 s 升到 4.453 s，说明视觉预算不能单独代表实际成本。

## 复现

在仓库根目录执行。依赖两份开发题单、原图和本地模型。以下流程复用 Phase 1 已有原图及 Full 记录。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
d=results/savp_phase15
args=(--model Qwen3-VL-8B-Thinking --config configs/savp/phase15_dev45.json --gpu 0)
python scripts/savp_gate_dev45.py --prepare-only
python -m vreason run savp_calib "${args[@]}" --output "$d/full" --set savp.evidence_gate=off
python -m vreason run savp_calib "${args[@]}" --output "$d/combined" --set savp.gate_detector_min=0.50
python -m vreason run savp_calib "${args[@]}" --output "$d/conservative"
python scripts/benchmark_savp_gate.py
python scripts/benchmark_savp_gate.py --conservative
python scripts/savp_gate_dev45.py --verify-gpu
```

缺少原有生成时，在最后一行前运行以下第一条命令，再用第二条替换最后一行。

```bash
python -m vreason run savp_cot "${args[@]}" --output "$d/fresh_qa" --set savp.evidence_gate=off 'savp.conditions=["baseline","savp_static"]'
python scripts/savp_gate_dev45.py --verify-gpu --fresh
```

[消融与门槛扫描](../../results/savp_phase15/ablation.json) · [逐题决策](../../results/savp_phase15/decisions.jsonl) · [门控后预览](../../results/savp_phase15/conservative/quality_report.md)
