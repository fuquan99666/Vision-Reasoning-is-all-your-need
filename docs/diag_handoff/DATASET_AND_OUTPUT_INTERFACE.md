# 诊断实验套件：评测集输入/输出接口规范

本文档面向算法组与实验组（含自动化 Agent），明确规定诊断实验套件中**评测集输入接口**、**逐条推理输出格式**、**空间注意力文件格式**以及**自定义扩展点**。

> **评测集灵活性说明**：具体评测集不作硬性锁定，实验组可通过内置 `tsv` / `jsonl` 适配器或 `register_benchmark` 自行替换或增补任意测试数据集；但为确保各组诊断实验具备统计效力与跨任务可比性，建议尽量参照推荐的 **`191 + 200 + 200`** 规模（如 `V*Bench` 191 + `HRBench-8K` 200 + `MathVista_MINI` 200，或同类替代基准每类 ~200 题）。

---

## 1. 评测集输入接口（`DiagSample`）

所有诊断方法（`diag_perturb` / `diag_repeat` / `diag_inject`）均通过 [datasets.py](../../src/vreason/diagnostics/datasets.py) 统一消费 `DiagSample` 对象，**下游推理引擎不感知任何特定数据集的列名差异**：

```python
@dataclass
class DiagSample:
    id: str                      # 样本全局唯一 ID（如 "VStarBench_12", "HRBench_45", "MathVista_MINI_103"）
    benchmark: str               # 基准名称
    image: PIL.Image.Image       # RGB 图像对象
    question: str                # 已整理好的用户问题文本（选择题自动补全 Options 与答题格式提示）
    kind: Literal["mcq", "open"] # "mcq" 选择题 或 "open" 开放数值/文本题
    gold: str                    # 标准答案（mcq 为单个大写字母 "A"~"J"，open 为标准答案文本/数值）
    choices: list[str]           # 选项文本列表（open 题为空列表）
    answer_type: str | None      # 可选：open 题类型 ("integer" | "float" | "text")
    precision: int | None        # 可选：数值题保留小数位
    category: str | None         # 可选：子任务分类（如 "relative_position" / "direct_attributes" / "fsp" / "fcp"）
    meta: dict[str, Any]         # 原始辅助元数据
```

### 1.1 内置 5 种数据源适配器

| `diag.benchmark` | 适用数据集 | 支持格式与列名约定 |
| :--- | :--- | :--- |
| `vstar` | V\*Bench | VLMEvalKit `VStarBench.tsv`（`index, image, question, A..D, answer, category`）或 HF 目录 `test_questions.jsonl` + 相对路径图片 |
| `hrbench` | HRBench-8K / 4K | VLMEvalKit `HRBench8K.tsv` / `HRBench4K.tsv` 或 HF `.parquet` |
| `mathvista_orig` | MathVista\_MINI 等 | `data/visualswap_orig/<subset>.tsv`（复用已有 TSV，支持 `MathVista_MINI` / `MathVerse_MINI` / `MathVision` / `MMMU_Pro_10c`） |
| `tsv` | 任意 VLMEvalKit TSV | 必须提供 `diag.data_path`；自动识别 `id/index/pid`、`image`（base64 或文件路径）、`question`、`A..J` 或 `choices`、`answer`、`category` |
| `jsonl` | 任意自定义 JSONL | 必须提供 `diag.data_path`（可选 `diag.image_root` 解析相对图路径），每行格式见下方示例 |

**通用 `jsonl` 单行示例（零代码接入新数据集）**：

```json
{
  "id": "custom_001",
  "image": "images/001.jpg",
  "question": "What color is the mug to the left of the laptop?",
  "choices": ["Red", "Blue", "White", "Black"],
  "answer": "B",
  "kind": "mcq",
  "category": "relative_position"
}
```

### 1.2 代码扩展新 Benchmark / 新 Saliency 模型

- **注册自定义数据集加载器**：
  ```python
  from vreason.diagnostics.datasets import DiagSample, register_benchmark

  def load_my_bench(data_path, image_root, subset, mcq_instruction, append_mcq_instruction) -> list[DiagSample]:
      ...

  register_benchmark("my_bench", load_my_bench)
  ```
- **注册外部 Saliency 模型（如 DINOv2 / CLIPSeg）**：
  ```python
  from vreason.diagnostics.perturb import register_saliency_provider

  def my_saliency(image, question, grid_h, grid_w):
      # 返回 shape=(grid_h, grid_w), float32, 值越大代表越关键
      ...

  register_saliency_provider("dino", my_saliency)
  ```

---

## 2. 评分与异常感知输出接口（`DiagScore`）

每条模型输出经 `score_diag_sample(sample, output_text, think_end="</think>", hit_max_tokens=...)` 统一解析为：

- `score`: `1.0` 或 `0.0`（优先从 `</think>` 后的 `answer_text` 解析答案，避免思考过程里的中间猜测误判；若未闭合 `</think>` 则回退全文解析）
- `pred`: 解析出的预测字母 / 数值 / 字符串（无法解析时为 `null`）
- `has_think_end`: 是否正常闭合 `</think>`
- `truncated`: 是否撞到 `max_new_tokens` 上限且未闭合 `</think>`
- `issue_aware`: 布尔值，自动探测模型是否在推理中明确意识到图片缺失、全噪声、被遮挡或无法辨认（支持中英文规则）
- `issue_evidence`: 命中的证据短语列表（如 `["noise_image_en:random noise"]`）

---

## 3. 磁盘输出文件规范

单次实验输出目录 `results/<exp_name>/` 结构固定如下：

### 3.1 `records.jsonl`（多卡分片时为 `records_shard<i>of<N>.jsonl`）

每行一条 `(sample_id, condition)` 完整 JSON 记录，关键字段：

```json
{
  "id": "VStarBench_0",
  "benchmark": "VStarBench",
  "category": "direct_attributes",
  "kind": "mcq",
  "gold": "B",
  "condition": "periodic_vision_text",
  "method": "diag_inject",
  "model": "Qwen3-VL-8B-Thinking",
  "image_size": [1920, 1080],
  "question": "...",
  "output": "纯模型生成文本（不含注入标记，用于干净评分）",
  "annotated_output": "带 [INJECT #1 ...] 标记的完整轨迹（用于人工审查 CoT）",
  "score": 1.0,
  "pred": "B",
  "has_think_end": true,
  "truncated": false,
  "issue_aware": false,
  "issue_evidence": [],
  "input_tokens": 1120,
  "generated_tokens": 342,
  "think_end_step": 318,
  "n_image_runs": 1,
  "grid_hw": [24, 42],
  "n_injections": 2,
  "injection_events": [
    {"injection_idx": 0, "step": 230, "kv_start": 1350, "kv_end": 2370, "chunk_len": 1020, "image_tokens": 1008, "mode": "periodic_vision_text", "trigger": "think_end_fallback"}
  ],
  "attention_summary": {
    "n_samples": 26,
    "shallow": {"system": 0.04, "image_orig": 0.11, "question": 0.09, "cot": 0.62, "injected_image": 0.08, "injected_other": 0.03, "total_image": 0.19, "total_image_first20pct": 0.24, "total_image_last20pct": 0.14},
    "mid": {"...": "..."},
    "deep": {"...": "..."}
  },
  "attention_trace": [
    {
      "step": 0,
      "kv_len": 1121,
      "phase": "think",
      "shallow": {"system": 0.05, "image_orig": 0.22, "question": 0.30, "template": 0.38, "cot_think": 0.05, "cot_answer": 0.0, "cot": 0.05, "injected_image": 0.0, "injected_other": 0.0, "total_image": 0.22, "mass_sum": 1.0},
      "mid": {"...": "..."},
      "deep": {"...": "..."}
    }
  ],
  "spatial_file": "spatial_maps/VStarBench_0__periodic_vision_text.npz",
  "preview_file": "VStarBench_0__orig.png",
  "elapsed_s": 14.2
}
```

> **分区注意力严格归一化保证**：在每个采样步、每个深度组中，`system + image_orig + question + template + cot_think + cot_answer + injected_image + injected_other == 1.0`（`mass_sum` 供自动验收自检）。在实验 4 (`diag_repeat`) 中还会额外记录 `image_orig_per_copy: [copy1, copy2, ...]`。

### 3.2 `spatial_maps/<id>__<cond>.npz`（2D 空间注意力压缩矩阵）

| 数组键名 | Shape & Dtype | 含义 |
| :--- | :--- | :--- |
| `maps` | `(S, 3, H_m, W_m)` `float16` | `S` 个时间快照 × 3 个深度组（`0=shallow, 1=mid, 2=deep`）× ViT 合并后 2D 网格 |
| `steps` | `(S,)` `int32` | 每个快照对应的解码步号 |
| `phases` | `(S,)` `str` | 对应阶段（`"think"` / `"post_inject"` / `"answer"`） |
| `image_size` | `(2,)` `int32` | 原图 `(width, height)` |
| `saliency_grid` | `(H_m, W_m)` `float32` | （仅实验 3 遮挡条件）用于指导遮挡的显著性热力图 |
| `mask_grid` | `(H_m, W_m)` `bool` | （仅实验 3 遮挡条件）被遮挡 patch 布尔掩码（`True`=被遮挡） |

### 3.3 `report/`（汇总与 Hub 上传目录）

由 `python -m vreason summarize diag --root <dir> --plots` 自动生成，详见 [EXPERIMENT_GROUP_GUIDE.md](./EXPERIMENT_GROUP_GUIDE.md#5-跑完后如何找结果图表与上传-hub)。
