# Full 回到 24 题开发集

## 答案与定位

使用 Qwen3-VL-8B-Thinking、greedy、2048 输出 token。沿用原图与原版静态池记录，Full 重新生成 24 条。按实际输入检查随机对照，有 6 题需重新生成，其余 18 题复用相同的原图、问题、随机框和输出尺寸。两组每题视觉 token 一致。新增 30 条生成均未触顶或解析失败。仅使用 pilot24，未运行留出集。

| 条件 | 属性 | 关系 | 合计 | 准确率 |
|---|---:|---:|---:|---:|
| 原图 | 9/12 | 10/12 | 19/24 | 79.17% |
| 匹配随机 | 9/12 | 10/12 | 19/24 | 79.17% |
| 原版静态 | 9/12 | 11/12 | 20/24 | 83.33% |
| Full | 10/12 | 11/12 | 21/24 | 87.50% |

Full 对匹配随机提高 8.33 个百分点，配对 bootstrap 95% 区间 [−8.33, 25.00]，精确 McNemar p=0.625。对原版提高 4.17 个百分点，区间 [−8.33, 16.67]，p=1。开发题结果有较大不确定性。12 道关系题的裁剪输入、视觉 token、生成全文、选项与得分逐项相同。原版和 Full 都错了 159。

| 题号 | 原版至 Full | 复核 |
|---|---|---|
| 1 簸箕 | D → C，救回 | [原框](../../results/savp_phase1/retrieval/previews/VStarBench_1_crop.png)对准垃圾桶，[新框](../../results/savp_phase1/revisit24/full/previews/VStarBench_1_crop.png)包含蓝色簸箕和扫帚 |
| 20 铲子 | C → C | [原框](../../results/savp_phase1/retrieval/previews/VStarBench_20_crop.png)是雪中的柱状物，[新框](../../results/savp_phase1/revisit24/full/previews/VStarBench_20_crop.png)能看见手持蓝铲 |
| 62 摩托车 | B → D，救回 | 原版密度不足回退，[新框](../../results/savp_phase1/revisit24/full/previews/VStarBench_62_crop.png)定位到远处摩托车 |
| 81 旗帜 | A → C，误伤 | 原版回退答对，[新框](../../results/savp_phase1/revisit24/full/previews/VStarBench_81_crop.png)局部呈白色三角形，模型据此选择白色。无法确认它就是题目所指的旗帜 |
| 25 自行车 | 均错 | 重检后仍没有合格证据 |

## 时间和触发实验

单卡独占，先预热一次，再对同一题交错切换策略，两轮顺序互逆。计时绕过缓存，从已解码的 PIL 图和已解析的问题开始，到检索候选排序完成为止，前后同步 CUDA。含图块预处理，排除加载模型、读图、裁剪规划和 VLM 推理。每题每策略两次计时，均值和 P95 汇总所有测量，调用次数按单轮计。关系题不切换策略，单独测量。耗时单位为毫秒。

| 属性策略 | 触发题 | 局部 DINO 次数 | 全局检测 | SigLIP 选块 | 局部检测及兜底 | 去重排序 | 平均 | P95 | 答对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0 | 0 | 167 | 0 | 0 | 20 | 188 | 224 | 9/12 |
| top2 | 9 | 18 | 168 | 157 | 207 | 40 | 573 | 730 | 9/12 |
| full | 9 | 36 | 165 | 158 | 408 | 50 | 781 | 1015 | 10/12 |
| adaptive | 8 | 30 | 167 | 116 | 336 | 49 | 668 | 1020 | 10/12 |

- Full 触发原因包括无框 4 题、检测分低于 0.30 的 1 题、在 [0.30, 0.50) 的 3 题、高置信但面积小于 0.1% 的 1 题。局部 DINO 占属性检索均时约 52%，选块约 20%。
- 关系题 5/12 触发，局部检测 6 次，均时 486 毫秒。仅 127 最终挂载，177、150、132 密度不足，184 目标缺失。后续可在关系重检前估计已知目标框的最小联合面积，先验证是否能安全排除无效搜索。
- top2 保留前两块，62 回退后答错，20 又选到旧误检。adaptive 对已有合格且分数至少 0.50 的微小框跳过额外重检，对低分但合格的全局框只编码 9 个细网格，局部检测分至少 0.50 且与合格全局框 IoU 至少 0.50 时提前结束。缺框时保留 14 视图和 4 次重检上限。
- adaptive 在 22 跳过四次检测，在 1 提前两次结束。属性检索均时减少 14.4%，P95 没有改善。按属性与关系各半折算，整体检索均时约从 634 降至 577 毫秒。不能据此推算端到端提速。
- 四个策略实际运行检索。额外三个策略按题号、问题、同一原图、整数裁剪坐标、输出尺寸与 token 预算匹配已有 greedy 记录来比较得分。adaptive 仅 22 切回旧输入。top2 的 20、23、62 切回旧输入。off 的 8 题切回旧输入或原图。脚本在遇到未生成的输入时会报错。Full 是对照版本，adaptive 为可选策略，未替换默认配置。

## 复现实验

从仓库根目录运行。需要已有 pilot24 题单和原版三组记录。选择一个新目录，预热计时期间让 GPU 独占。若以后模型或数据改变，需先用相同设置重建原版记录。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
d=results/savp_phase1/revisit24_repeat
args=(--model Qwen3-VL-8B-Thinking --config configs/savp/phase1_static.json --gpu 0)
opts=(savp.refine_attributes=true "savp.retrieval_dir=$d")
python -m vreason run savp_calib "${args[@]}" --output "$d/full" --set "${opts[@]}"
python -m vreason run savp_cot "${args[@]}" --output "$d/full_qa" --set "${opts[@]}" 'savp.conditions=["savp_static"]'
python scripts/profile_savp_pilot24.py --root "$d"
python scripts/compare_savp_pilot24.py --root "$d" --prepare-random
python -m vreason run savp_cot "${args[@]}" --output "$d/matched_random" --set "${opts[@]}" 'savp.conditions=["random_crop"]' "diag.data_path=$d/random_changed.jsonl"
python scripts/compare_savp_pilot24.py --root "$d"
```

在新的输出目录中使用 savp.refine_attributes=true 和 savp.refinement_policy=adaptive 可单独运行优化策略。策略开关只改变属性题，候选缓存按策略隔离。

[配对结果与复用来源](../../results/savp_phase1/revisit24/comparison.json) · [耗时汇总](../../results/savp_phase1/revisit24/timing.json) · [逐次计时及裁剪](../../results/savp_phase1/revisit24/profiles.jsonl) · [Full 检索预览](../../results/savp_phase1/revisit24/full/quality_report.md)
