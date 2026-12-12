# SAVER 第一步 · Dev45 离线候选检查

**决定：跳过 Static A+B，下一步做固定 A→A。** 7 个不同备选都出现在 E2 答对的题里。第 12 题是另一只拖鞋，其余 6 个偏离问题目标。未发现能纠正首选定位的 B。这里仅判断定位与潜在干扰，不能据此推断加图会使模型答错。

## 四道错题

- **15**　两个小区域都很模糊，无法确认是否为行李箱。第二名可靠性不足，第三名为建筑立面。
- **18**　首选是船边一块斑驳的平面，第二名是矩形物体，均无法确认是凳子。第二名未达到候选准入条件，第三名为船头。报告中应保留定位不确定性。
- **25**　自行车没有缓存候选，无 A。无法区分未检出与早期筛除。
- **159**　关系题有两个摩托车候选和一个街道候选，联合裁剪因 low_density 回退，无 A。街道是第二个角色。

## 复查口径

在仓库根目录运行 `OMP_NUM_THREADS=1 .venv/bin/python -m scripts.savp_topk_dev45`。仅使用已有 pilot24 和 dev_extra21、Dev45 缓存及对应图像。无需加载模型权重。输出到 `results/savp_phase15/topk/`。

- `review0.jpg` 至 `review4.jpg` 左侧红、绿、青框对应右侧按 rank 降序的前三名，展示时外扩 25%。目视记录见 [TSV](topk_review.tsv)，按排名填写命中与同实例序号，绑定框坐标摘要。判读来自助手单次看图，未经独立人工复核。仅供分析。
- `audit.json` 的 groups 保留各目标全部候选、来源、归一化框、检测或来源分、语义分、rank、与 A 的分差及 IoU。缓存已做 NMS，之前的淘汰原因未知。使用 16 像素 patch 和 2 倍合并，在 45 题上核对 E2 选框、裁剪框、尺寸、token 与决策。
- `table.md` 为下表。有效数统计全部缓存候选中单独通过原规划器与门控的数量，含 A。仅有实际裁剪才记 A。B 列展示首个与 A 去重后的备选，即使被拒也保留判读，失败不递补。第 24 题 A 排第二，故 A 减 B 的 rank 差可为负，分差不代表概率。missing_target 表示没有符合准入条件的目标。
- Y 表示目标清晰，N 表示偏离，? 表示无法确认，— 表示不适用或无拒绝。第 0、19、23、29 题通过规则后仍为同一实例。目视排除只用于统计，自动规则仍选出 11 个。关系题沿用 E2。

单目标属性题 33/45，有 A 26/33，备选独立通过 11/26，排除目视同实例后可用 B 7/26。其中 A 错 B 对 0，A 对 B 错 6，无法判断 0，分母均为 7。

| ID | 目标 | 有效候选数 | A/B 分差 | A 命中 | B 命中 | 第三名命中 | B 拒绝原因 | E2 |
|---|---|---|---|---|---|---|---|---|
| 0 | glove | 3 | 0.284 | Y | Y | Y | 同实例 | 对 |
| 1 | dustpan | 1 | — | — | — | N | 无 A / large_on_global | 对 |
| 2 | poster | 1 | — | Y | — | — | 无备选 | 对 |
| 3 | scarf | 2 | 0.571 | Y | N | N | — | 对 |
| 4 | woman | 2 | 0.593 | Y | N | N | — | 对 |
| 5 | cart | 0 | — | — | — | — | 无 A / large_on_global | 对 |
| 6 | candles | 3 | 0.071 | Y | Y | N | large_on_global | 对 |
| 7 | apple logo | 1 | 1.329 | Y | N | N | large_on_global | 对 |
| 8 | stool | 1 | 1.174 | Y | N | N | large_on_global | 对 |
| 9 | tissue box | 1 | 0.629 | Y | N | N | weak_evidence | 对 |
| 10 | helmet | 1 | — | Y | — | — | 无备选 | 对 |
| 11 | shirt | 0 | — | — | — | N | 无 A / large_on_global | 对 |
| 12 | slippers | 3 | 0.010 | Y | Y | ? | — | 对 |
| 13 | cart | 2 | 0.801 | Y | N | N | large_on_global | 对 |
| 14 | clock | 2 | 0.662 | Y | N | — | — | 对 |
| 15 | suitcase | 1 | 0.314 | ? | ? | N | weak_evidence | 错 |
| 16 | shirt | 2 | 0.225 | Y | N | N | — | 对 |
| 17 | bicycle | 0 | — | — | — | — | 无 A / large_on_global | 对 |
| 18 | stool | 1 | 0.498 | ? | ? | N | missing_target | 错 |
| 19 | bucket | 2 | 0.556 | Y | Y | ? | 同实例 | 对 |
| 20 | shovel | 1 | 0.313 | Y | N | Y | weak_evidence | 对 |
| 21 | sail | 4 | 0.088 | Y | N | N | — | 对 |
| 22 | suv car | 1 | 0.971 | Y | N | — | large_on_global | 对 |
| 23 | handbag | 3 | 0.162 | Y | Y | ? | 同实例 | 对 |
| 24 | car | 1 | -0.031 | Y | Y | ? | missing_target | 对 |
| 25 | bicycle | 0 | — | — | — | — | 无 A / missing_target | 错 |
| 26 | parachute | 3 | 0.066 | Y | N | N | — | 对 |
| 27 | motorcycle | 1 | 0.021 | Y | Y | ? | missing_target | 对 |
| 28 | jacket | 1 | 0.982 | Y | N | N | low_density | 对 |
| 29 | cap | 4 | 0.123 | Y | Y | N | 同实例 | 对 |
| 62 | motorcycle | 1 | — | ? | — | — | 无备选 | 对 |
| 81 | flag | 0 | — | — | — | N | 无 A / weak_evidence | 对 |
| 113 | bucket | 0 | — | — | — | ? | 无 A / large_on_global | 对 |
| 127 | seesaw / vehicle | — | — | — | — | — | 关系题 | 对 |
| 132 | soccer ball / water dispenser | — | — | — | — | — | 关系题 | 对 |
| 143 | man / lamp post | — | — | — | — | — | 关系题 | 对 |
| 144 | handbag / umbrella | — | — | — | — | — | 关系题 | 对 |
| 150 | suitcase / river | — | — | — | — | — | 关系题 | 对 |
| 159 | motorcycle / street | — | — | — | — | — | 关系题 | 错 |
| 163 | kid / kid | — | — | — | — | — | 关系题 | 对 |
| 164 | car / pool | — | — | — | — | — | 关系题 | 对 |
| 174 | slide / life buoy | — | — | — | — | — | 关系题 | 对 |
| 177 | soccer ball / bench | — | — | — | — | — | 关系题 | 对 |
| 181 | balloon / balloon | — | — | — | — | — | 关系题 | 对 |
| 184 | scooter / cyclist | — | — | — | — | — | 关系题 | 对 |
