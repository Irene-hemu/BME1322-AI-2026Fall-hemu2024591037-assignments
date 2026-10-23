# 01 特征诊断

## 研究问题

V0.4 的剩余错误集中在 3↔5、4/7/8/9 和 2/8。V0.4 的 12 个节点没有“孔洞位置、显著孔洞数、笔画端点、侧边连续性”的表示。本阶段构造 18 个新候选特征，与 V0.4 的 43 特征池合并成 61 特征池，先回答：

1. 新特征是否带有独立于 V0.4 12 节点的类别信息？
2. 新特征是否与现有节点高度冗余？
3. 把 18 个新特征全部加入 NB，能否提高表示上界？
4. 新特征对 3v5、4v9、7v9、8v9、2v8 的单变量分离能力如何？

## 协议

- 固定 54,000 张三折 OOF，种子 `2024591037`；
- 每折只用训练折拟合 FI-MDL（最多 5 状态），在验证折上计算 MI，再按折样本数加权平均；
- 单特征 NB 同样是每折训练/验证；
- 冗余度：连续特征与 V0.4 12 节点的最大绝对 Pearson 相关；
- 错误对 AUC：连续特征上的 Mann–Whitney AUC；
- 不读取官方测试集。

## 关键结果

| 池 | 特征数 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|---:|
| V0.4 43 特征池 | 43 | 0.9303 | 0.9298 | 0.5496 |
| V0.5 61 特征池 | 61 | 0.9283 | 0.9276 | 0.9531 |
| 仅 18 个新特征 | 18 | 0.7977 | 0.7965 | 1.6553 |

- 新特征单独不足以构成模型，它们是互补信息；
- 61 特征全 NB 低于 43 特征全 NB，说明 NB 会把相关特征重复计数，必须只使用互补子集；
- 最强的新特征：`endpoint_bottom_share`（MI 1.196，单特征 NB 0.406）、`skeleton_endpoint_count`（MI 1.016，4v9 AUC 0.953）、`largest_hole_centroid_y`（MI 0.989，4v9 AUC 0.893）；
- 3v5 上，`upper_right_slope` AUC 0.923、`left_vertical_coverage` AUC 0.706、`top_bar_coverage` AUC 0.637。

## 输出

| 文件 | 内容 |
|---|---|
| `feature_matrix_v0_5_ext.npz` | 54k × 18 新特征（`new_values`）、标签、名称；43 列 V0.4 特征仍从 `v0_4/02_feature_study/feature_matrix_v0_4_ext.npz` 读取 |
| `feature_diagnostics.csv` | 每个特征的 MI、单特征 NB、冗余、错误对 AUC |
| `feature_pool_upper_bound.csv` | 43/61/18 特征池的 NB OOF 上界 |
| `summary.json` | 协议、上界、Top 新特征 |

## 复现

```bash
python experiments/bayes_net/v0_5/01_feature_diagnostics/run_v0_5_01_diagnostics.py
```

首次运行会提取 54k 图像的新特征并缓存；后续复用缓存。
