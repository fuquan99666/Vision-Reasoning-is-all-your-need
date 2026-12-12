# E3 固定重放 · CPU 预检

> **GPU 复查**　下方增量实现未通过 8B 数值检查。复现正式实验请使用[完整前缀重算命令](SAVER_REPLAY_DEV45.md)。

依据 [Top-K 检查](SAVER_TOPK_DEV45.md)，先验证 A→A。仅用 pilot24 与 dev_extra21。以下为 E2 轨迹推算和 CPU 测试，没有 E3 动态评分。

## 复现

在仓库根目录执行，依赖已有 Phase 1 和 Phase 1.5 缓存。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.savp_prepare_replay
.venv/bin/python -m unittest discover -s tests -p 'test_savp*.py'
```

在独立终端执行以上命令，避免影响后续 GPU 会话。输出放在 `results/savp_replay/dev45/preflight/`。dev45.jsonl 和 smoke4.jsonl 记录图像相对路径、题干、门控结果、裁剪框、尺寸、视觉 token 数与 RGB SHA-256。29 张 A 已从原图重建并与 Phase 1.5 PNG 缓存逐像素比对。e2_reference.jsonl 单独存放历史输出和预期触发，禁止用它控制在线解码。

## 预期覆盖

E2 为 41/45，生成 4558 token。16 道无图，7 道有图但思考提前结束。若 E2 前缀完全复现且上下文足够，预计 22/29 道有图题进入重放，占全部 22/45。预计新增 4132 个视觉 token 和 44 个视觉分隔符，不加文字指令。

| 冒烟 ID | E2 结束标记 step | 预期行为 |
|---|---:|---|
| 3 | 28 | 提前结束，不插图 |
| 0 | 163 | 写入 step 31 后重放一次 |
| 18 | 120 | 同上，检查局部图身份 |
| 25 | 106 | 无 A，保持原路径 |

## 接入与 CPU 验收

[引擎](../../src/vreason/savp/engine.py) 已接入 [调度器](../../src/vreason/savp/replay.py)。`replay_fixed` 与 `savp_static` 共用同一份门控计划。首次视觉前向时保留最后一张图的嵌入与各层 DeepStack 特征，触发时用新位置和两个视觉分隔符写入 KV，无文字提示。视觉 token 与分隔符在 replay_visual_tokens 和 replay_delimiter_tokens 单列，初次输入 visual_token_counts 不变。重放没有新增候选槽位，统计使用 replay.inserted_step。

step 从零开始。第 32 个思考 token 写入 KV 后检查，若该位置已经结束思考则跳过。上下文预算预留全部剩余生成长度。signal_step、request_step、inserted_step 分别记录检测、请求、成功插入，skip_reason 记录回退。事件里的 image_span 为左闭右开 KV 区间。

[CPU 测试](../../tests/test_savp_replay.py) 覆盖调度边界、上下文预算、重复插入保护、无图和提前结束回退。随机小型 Qwen3-VL 使用合成像素和固定文本序列，比较增量与原生完整多模态前向的嵌入、位置和下一 token logits，浮点容差 atol、rtol 均为 1e-5。测试通过，尚未验证 8B 权重和实际处理器。

## GPU 可用后再执行

在能看到 GPU 的新终端运行。使用预检生成的四题原格式题单，不加通用 `--smoke`，保留 2048 生成上限。使用新输出目录，避免混入旧记录。

```bash
d=results/savp_replay/dev45
args=(--model Qwen3-VL-8B-Thinking --config configs/savp/phase15_dev45.json --gpu 0)
pair='savp.conditions=["savp_static","replay_fixed"]'
.venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/smoke4" \
  --set "$pair" savp.replay_verify=true "diag.data_path=$d/preflight/smoke4_questions.jsonl"
.venv/bin/python -m scripts.savp_check_replay "$d/smoke4" --smoke4
```

[核验脚本](../../scripts/savp_check_replay.py) 检查完整配对、历史 E2 输出、裁剪像素指纹、前缀 token、触发时点、KV 和图像区间、回退一致性。冒烟开启独立完整重算，记录最大 logits 差、最大概率差、总变差距离和 argmax 一致性。暂定工程验收条件为 argmax 一致且总变差距离 ≤ 0.01，四题均无截断或解析失败。该容差尚未在 8B 上验证。若失败先排查，勿据此报告动态准确率。完整重算有额外耗时，冒烟不作速度比较。

四题通过后再运行 Dev45，完整重算默认关闭。

```bash
.venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/paired" --set "$pair"
.venv/bin/python -m scripts.savp_check_replay "$d/paired"
```
