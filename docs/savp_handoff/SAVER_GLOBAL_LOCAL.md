# SAVER · 原图和局部证据是否值得一起重放？

[实验计划](SAVER_DEMAND_REFINEMENT_PLAN.md) · [E2 / E4 基线](SAVER_REPLAY_DEV45.md)

## 结论

**保留 E2 为默认，继续用 E4 作为动态基线。** 在 20 次相同触发位置上，G+A 与 A 的输出文本全部不同，但 45 题的选项逐题相同。多给原图增加 65,832 个视觉 token，没有观察到额外救回。G+L 与 E2 的选项完全一致，相比 E4 少答对 1 题。这组开发数据不支持把全分辨率原图设为每次重放的必选项，也不足以证明原图普遍有害。

| 重放内容 | 正确 | 相对 E2 救回 / 误伤 | 文本变化 | 新增视觉 token | 生成 token |
|---|---:|---:|---:|---:|---:|
| E2 无 | 41/45 | — | — | 0 | 4558 |
| E4 首选 A | 42/45 | 1 / 0 | 17 | 3574 | 5183 |
| 原图 G | 41/45 | 0 / 0 | 20 | 65832 | 5180 |
| 原图 + 首选 G+A | 42/45 | 1 / 0 | 20 | 69406 | 5358 |
| 动态局部图 L | 42/45 | 1 / 0 | 17 | 3574 | 5427 |
| 原图 + 动态局部图 G+L | 41/45 | 0 / 0 | 20 | 69406 | 5090 |

全部 45 题均计分，无截断、未解析。文本变化按 output 字符串与 E2 精确比较，可能只涉及格式。各重放组实际插入 20/29 道有图题，25 道未插入的输出与 E2 完全一致。两轮四题冒烟共 8 次实际插图，下一词总变差均为 0。

## 局部池有多少选择空间？

在 29 个有 A 的样本上可构建 26 张扩框图和 6 张细节图。20 次在线触发中，0、14 改用细节，2、15、18 改用上下文，全部与静态前缀预演一致。其余 15 题沿用 A，其中 5 题无法进一步放大，5 题未识别具体需求，3 题为关系题，2 题进入终答。核验未换图的 40 题，A 与 L、G+A 与 G+L 两对的解码 ID 分别完全相同。

仅看真正换图的 5 题，A 换成 L 有 3 题改写文本，选项全相同。G+A 换成 G+L 有 5 题改写文本，1 题由对变错。当前仅探索同一检测框的多尺度视图。若首选框偏离目标，扩大 1.5 倍仍可能没有可用证据。

### 第 15 题，哪个变化值得相信？

行李箱颜色标注为 D 棕色。前 35 个 token 完全一样。扩框图新增台阶和行人周边，仍难判断行李箱。下表 yellow 按忽略大小写的子串计，包含 yellowish。

| 内容 | 答案 | 生成 token | yellow 次数 |
|---|---|---:|---:|
| E2 | C 黑 | 83 | 0 |
| A | D 棕 | 732 | 17 |
| G | C 黑 | 113 | 0 |
| G+A | D 棕 | 428 | 7 |
| L | D 棕 | 928 | 22 |
| G+L | C 黑 | 98 | 0 |

L 最后仍在说 “Wait, no, maybe it's black. Wait, I need to pick one.”，G+L 则直接说 “The suitcase in the image is black.”。答对的几种路径都纠结于选项外的黄色。无法从分数推断它辨清了行李箱。第 15 题单题让 G+L 相比 L 少生成 830 token；其他 44 题合计反而多生成 493 token。

### 第 18 题，场景信息改变了解释吗？

G 提到了 floating market，G+A 提到 rust or patina，G+L 用 greenish 解释为生锈。扩框看到更多船体结构，但未能确认凳子身份。各组均答 B 钢，标注 C 塑料。下一步优先检查能否找到目标本身，保留一个同前缀无图重算对照，再考虑缩略全景或更复杂触发。

## 问题与范围

保留 VStar Dev45、Qwen3-VL-8B-Thinking、greedy、seed 0、上限 2048 和 conservative 门控。没有访问留出集。每题首次给原图 G，加门控通过的首选 A。原图在初始上下文一直可访问，下面的 G 特指在推理中完整重复提供一次原图。无 A 的 16 题保留原路径，包括只重放 G 的实验，以便保持覆盖一致。

## 实现与验收

- 所有重放沿用 E4。前 32 次预测预热，仍在思考且下一词熵首次 z > 2 时请求。在模型采样前插入，最多一次，不追加文字。对照复用 paired_full 中 E2 和 E4 的原始记录。四个新增条件均从头运行 45 题，在线解码不读历史输出。核验比较 E2 的首个信号、触发前全部 token、初始局部图哈希，以及 E4 的触发位置。无插图时对照 E2 的完整解码 ID。
- [CPU 证据池](../../src/vreason/savp/views.py)与首次展示列表分离。仅在动态选图组预先生成备选图。围绕通过门控的目标从原图裁剪，保留初始局部图的输出尺寸。上下文图将 A 的宽高扩大到 1.5 倍，遇边界时平移或缩小。细节图围绕检测框保留 10% 边距，限制放大倍数不超过 4。检查目标包含、面积、密度与重复像素。多角色题保留联合框。
- L 的选择使用题干解析结果与最新两句已生成文本。去掉选项列举内容，终答阶段保留 A；携带、相邻、归属等线索优先选上下文，颜色、材质、纹理等线索选细节。缺少对应图或没有具体线索则用 A。每种尺度只有一个候选，没有进行跨实例相似度检索。规则在查看历史 E4 轨迹后制定，不能用本轮估计泛化能力。
- [引擎](../../src/vreason/savp/engine.py)使用完整前缀重算，原图在前，局部图在后。每张图单独设置两个视觉分隔符与位置，分别登记图像区间。检查 DeepStack、KV 增量、像素哈希、网格和上下文预算。四题冒烟检查显式位置与原生位置，比较有缓存与无缓存下一词分布。首轮 G、G+A 后进一步加了预处理 patch 一致性检查，并停止为新路径复制未使用的预填充特征，L、G+L 使用这一版本。
- 成本列仅含新写入的视觉 token。G、A、L 各有 40 个额外分隔符，双图组各 80 个。生成时间受缓存和机器负载影响，完整重算还需重新编码已有前缀。含 G 的条件增加了上下文预算，无法分离全景语义与长度效应。没有单独测无图重算，E2 对重放组还混有计算路径变化。

## 复现

依赖 Phase 1.5 检索缓存、preflight 及 paired_full。复跑使用干净的输出目录，按顺序先验证再运行。最后一条命令重新核验两批 Dev45，生成 views_summary.json 和 views.html。用浏览器打开后可筛选换图或选项变化，图片路径相对于结果目录。

```bash
set -e
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
d=results/savp_replay/dev45
args=(--model Qwen3-VL-8B-Thinking --config configs/savp/phase15_dev45.json --gpu 0)
.venv/bin/python -m scripts.savp_pool_dev45
run_views() {
  local name=$1 modes=$2
  shift 2
  .venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/$name" \
    --set "savp.conditions=$modes" savp.replay_recompute=true "$@"
}
smoke=(savp.replay_verify=true "diag.data_path=$d/preflight/smoke4_questions.jsonl")
joint='["replay_global","replay_joint"]'
pool='["replay_local_pool","replay_joint_pool"]'
run_views joint_smoke "$joint" "${smoke[@]}"
.venv/bin/python -m scripts.savp_check_views "$d/joint_smoke" --smoke4
run_views joint45 "$joint"
.venv/bin/python -m scripts.savp_check_views "$d/joint45"
run_views pool_smoke "$pool" "${smoke[@]}"
.venv/bin/python -m scripts.savp_check_views "$d/pool_smoke" --smoke4
run_views pool45 "$pool"
.venv/bin/python -m scripts.savp_review_views
```
