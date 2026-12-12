# SAVP Phase 1 静态视觉池

目标是估计同题同预算下，问题引导的位置选择能否比随机位置提供更多有效证据。主比较为全部样本上的 savp_static 减 random_crop。另报相对原图 baseline 的整体收益和随机增图效应。

## 方法和约束

1. 模型读原题。仅检索端用 `evidence.py` 去提示、选项与格式要求，抽取实体、限定语、所属对象、属性或关系。比如粉发女子的手袋按 handbag 搜索，所属人物参与语义和位置评分。位置题保留两个角色与颜色等限定词。读取文字时定位载体。计数、图表和无法解析的题保留原图。规则以英文 VStar 句式为主。
2. `retrieval.py` 用 Grounding DINO 联合检索核心词和限定短语，分目标做 IoU 0.6 去重，最多保留 5 框。候选阈值 0.2，准入 0.3。检测分、SigLIP 的局部与上下文相似度、所属对象空间关系权重分别为 0.5、0.3、0.2，缺项重归一。未命中时比较原图及 2×2、3×3 重叠分块，最多重检两个优先块并映射回原图。单目标允许 z ≥ 1.8 的热图峰兜底。关系题必须有两个不同检测框。
3. `static_pool.py` 对属性、带上下文属性、关系联合框、文字载体分别每边留 15%、25%、10%、20%。裁剪上限为原图面积 60%、4 倍放大、524288 像素。局部 token 数除以原图 token 数与框面积占比的乘积，至少为 1.25 才挂载。过小框先扩窗。原图始终保留，生成前最多加一张图。关闭早停、APCD、动态触发、回滚、sink 和重锚。
4. 对照按 seed、题号和 random_repeat 确定随机平移，允许偶然重叠。准入、源框尺寸、输出尺寸、实际视觉 token 逐题相同。拒绝时两组都回退。汇总校验配对，报告救回、误伤、按题配对 bootstrap 95% 区间与双侧精确 McNemar。仅准入题和题型子组作探索性分析。

## 从仓库根目录复现

准备本地 VStar 数据和三个模型。固定切分清单为 configs/savp/vstar_phase1_split.json，脚本检查 191 个唯一题号和图片内容。开发集含属性、位置各 12 题，额外 21 题只排错，146 题内部留出。每次改变实验设置使用新输出目录。

```bash
source .venv/bin/activate
python scripts/prepare_savp_phase1.py
cfg=configs/savp/phase1_static.json
model=Qwen3-VL-8B-Thinking
out=results/savp_phase1/reproduction
python -m vreason run savp_calib --model "$model" --config "$cfg" --output "$out/retrieval" --gpu 0
# 审阅 quality_report.md 与 previews，黄色目标、绿色静态框、紫色随机框
python -m vreason run savp_cot --model "$model" --config "$cfg" --output "$out/pilot24" --gpu 0 --set dataset.max_samples=4
python -m vreason run savp_cot --model "$model" --config "$cfg" --output "$out/pilot24" --gpu 0 --set runtime.resume=true
python -m vreason summarize savp --root "$out/pilot24"
```

检索目录含 evidence_specs、candidates、crop_plans 三份 JSONL。默认复用 results/savp_phase1/retrieval/cache 下的候选。图片、题目、解析结果、检测参数或本地模型版本改变后重新计算。只改留边或生成预算可复用候选。修改检索算法须更新 phase1.py 的缓存版本。消融可分别关闭 savp.semantic_rerank 或 savp.local_search。可在独立目录追加 `--set 'savp.conditions=["random_crop"]' savp.random_repeat=1` 与第 2 次重复检查随机方差，按题汇总重复，禁止当作独立样本扩充 n。

## 首轮开发结果

Qwen3-VL-8B-Thinking，greedy，2048 输出 token。72 条完整记录，无触顶或未解析。原图与随机各 19/24，静态 20/24。静态救回手袋 23 和气球 181，误伤簸箕 1。主比较 +4.17 个百分点，95% 区间 [−8.33, 20.83]，p=1。相对原图平均耗时约 1.22 倍。两种裁剪均计入缓存中原始检索用时，含冷启动，不能据此声称加速。首轮仅记录含视觉编码的 prefill，后续 CUDA 运行另记 vision_ms，二者不可相加。

14/24 准入，8 题密度不足，2 题目标缺失。开发期非盲目视复核如下，不确定按失败处理。

| 题型 | 可辨认证据的题号 | 失败或不确定 | 准入后覆盖 |
|---|---|---|---|
| 属性 | 22、23、113、13、14、17 | 1 框到垃圾桶，20 未能确认铲子 | 6/8 |
| 关系 | 127、143、163、174、181 | 164 小车颜色难确认 | 5/6 |

属性覆盖未达 80% 开发目标。优先用 dev_extra21 检查相似物误检及候选排序，再冻结阈值、生成预算与随机种子。留出验证时对检索与生成统一追加 `--set diag.data_path=results/savp_plan/confirm146.jsonl`，新目录完整运行 146×3，保留失败与回退。开发集不进入确认性统计。

[21 道额外属性题的误检复核与 2×2 消融](DEV21_ABLATION.md)

[Full 回到 24 题开发集与重检耗时对照](PILOT24_REVISIT.md)

[Phase 1.5 证据挂载门控与 45 题消融](PHASE15_GATE.md)
