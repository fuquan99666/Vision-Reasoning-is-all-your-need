# SAVER · 何时重放同一张局部图

[计划](SAVER_REPORT_PLAN.md) · [Top-K 检查](SAVER_TOPK_DEV45.md) · [CPU 预检](SAVER_REPLAY_PREFLIGHT.md)

只用 pilot24 和 dev_extra21。沿用 Qwen3-VL-8B-Thinking、greedy、seed 0、上限 2048 和 conservative 门控。7 个不同备选都在 E2 正确题里，跳过 B 分支。所有重放都只插入相同的 A 和两个视觉分隔符，至多一次。无 A 或思考已结束则不插入。未调整 z 阈值。

## Dev45 三组配对结果

三组各重新生成 45 题。E2 逐题复现历史输出。无图或未插入时，解码 ID 和评分均与 E2 相同。下表的变化均相对 E2，按完整输出文本精确比较，包含格式变化。

| 策略 | 正确 | 救回 / 误伤 | 插入 / 29 | 位置中位数 | 二次视觉 token | 生成 token | 文本变化 | 截断 / 未解析 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 静态 | 41/45 (91.11%) | — | 0 | — | 0 | 4558 | — | 0 / 0 |
| E3 固定 | 41/45 (91.11%) | 1 / 1 | 22 | 32 | 4132 | 4759 | 21 | 0 / 1 |
| E4 熵触发 | 42/45 (93.33%) | 1 / 0 | 20 | 34 | 3574 | 5183 | 17 | 0 / 0 |

E3、E4 分别覆盖全部题的 22/45、20/45，另有 44、40 个分隔符。两者共同插入的 20 题中，5 题同位置、输出相同。其余 15 题中 13 题输出不同，最终选项全部相同。两策略净分差来自 E4 跳过第 21 题。没有观察到共同重放时换个时点能提高得分。

**建议保留 E2 默认配置，报告中主讲 E4。** E4 在本开发集未误伤，唯一救回样本出现大量重复。全组生成量多 625 token，单第 15 题就多 649，其他 44 题合计少 24。只有一个净变化，且参数和词表使用过开发数据，不足以证明普遍有效或统计上的非劣性。

### 推理输出发生了什么

- **15，行李箱颜色。** E2 用 83 token 判黑色 C。E3、E4 分别在 32、35 token 后重放，最后都选中标注的棕色 D。E4 在 732 token 中提到 yellow 17 次，反复说 “But the options don't have yellow.”，最后写 “Wait, the options include brown, so maybe D is the answer.”。E3 用了 250 token。裁剪目标本就不清晰，这个得分变化也可能来自选项排除。
- **21，帆上图案。** E2 正好在 step 32 生成思考结束符。E3 在此前插入，随后直接输出 (A) 并结束，缺失结束符。原评分器无法解析，按错计，不手工补分。E4 没有触发，保留了 E2 的 A。
- **18，凳子材质。** E2 讨论了画面可能是船的一部分，并把斑驳表面解释成钢材。E3、E4 都在 32 token 后插图，输出从 123 缩至 84 token，改谈纹理与颜色，仍答钢 B，标注为塑料 C。E5 四题对照只有此题插入。写完 “Let me check the second image again” 后（82 token）实际重放，接下来写 “Hmm, the stool here—wait, maybe it's a metal stool?”，最终仍答 B（127 token）。完整重算核验总变差为 0。此例表明明确要求回看后再给同一张图也可能延续原判断。

## 如何看结果

- E2 静态组在线记录首次熵信号，生成不受信号控制。核对历史 E2 文本、选项、得分、长度和思考结束位置。
- E3 在第 32 个 token 写入后检查。E4 用前 32 次预测熵的中位数和 MAD 预热，沿用 OnlineEntropyTracker 的非峰值 EMA 更新。先用当前分布预览 z，首次严格大于 2 时插图并重新计算下一词。预览不更新基线，实际采样的分布才进入历史。E4 可能和 E3 同时触发。
- first_spike.prediction_step 是即将采样的零起始预测序号，等于已写入 token 数。replay.inserted_step 是最后一个已写入 token 的零起始序号，少 1。报告和时间线使用已写入数。
- E5 按计划附录的英文表达式匹配最近 256 个解码字符。仅跑四题案例，使用离线逐前缀解码核对首次命中。词表来自看过的开发输出，不衡量泛化能力。

## 数值检查与开销

初次 GPU 冒烟使用历史增量 KV 实现。第 0、18 题的下一词 argmax 与完整重算一致，但总变差距离分别为 0.03088、0.03060，超过 0.01。保留 smoke4 失败记录。误差来源尚未定位，增量路径不参与以下对照。

改用 replay_recompute=true。插入时从原始输入、已写入的文本 ID 和再次提供的 A 像素重建整段 KV。显式拼接前缀、文本、图像位置，核对续写位置。冒烟参考路径由 HF 自动生成位置且关闭缓存。smoke_full 中 E3 和 E4 各插入两次，四次下一词总变差均为 0。该检查只验证完整重算路径。主实验关闭额外验证。视觉 token 仅计上下文增量，重算会再次编码原图和局部图，还会重算前缀，不能据此估算加速。重算本身也可能改变数值，缺少同位置无图重算对照，无法单独归因于视觉内容。

## 复现

从仓库根目录运行，依赖本地模型、Phase 1.5 缓存和预检文件。复跑请使用新目录。先确认四题通过再运行 45 题。

```bash
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
d=results/savp_replay/dev45
args=(--model Qwen3-VL-8B-Thinking --config configs/savp/phase15_dev45.json --gpu 0)
arms='savp.conditions=["savp_static","replay_fixed","replay_entropy"]'
smoke=(savp.replay_verify=true "diag.data_path=$d/preflight/smoke4_questions.jsonl")
.venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/smoke_full" \
  --set "$arms" savp.replay_recompute=true "${smoke[@]}"
.venv/bin/python -m scripts.savp_check_replay "$d/smoke_full" --both --smoke4
.venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/paired_full" \
  --set "$arms" savp.replay_recompute=true
.venv/bin/python -m scripts.savp_check_replay "$d/paired_full" --both
.venv/bin/python -m vreason run savp_cot "${args[@]}" --output "$d/reflection4" \
  --set 'savp.conditions=["savp_static","replay_reflection"]' savp.replay_recompute=true "${smoke[@]}"
.venv/bin/python -m scripts.savp_check_replay "$d/reflection4" --reflection --smoke4
```

核验脚本的 --both 在结果目录生成 review.html。用浏览器打开，按 E2 思考长度查看时间线，展开逐题查看 A 和带标记的输出。标记不进入模型。原始文本在 records.jsonl 的 output 字段。
