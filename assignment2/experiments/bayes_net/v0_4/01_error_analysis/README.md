# V0.4-01：基线复现与 2/3/5 错误分析

## 目的

在不读取官方测试集的前提下，复现 V0.3 最优基线（H04 + D6b + FI-MDL max_states=4），并用 OOF 错误样本检验“上下开口方向表示不足”的假设。

## 协议

- 数据：固定 54,000 张训练子集，三折 OOF，种子 `2024591037`；
- 特征：H04 的 12 个特征 + 23 个 V0.4 候选特征（用于诊断，不进入基线模型）；
- 基线：H04 + D6b + FI-MDL(max_states=4) + alpha=1.0；
- 官方测试集：未使用。

## 结果

基线复现：

| 指标 | 数值 |
|---|---:|
| Accuracy | 0.8293 |
| Macro-F1 | 0.8262 |
| Log Loss | 0.5536 |

与 V0.3-04 记录完全一致。

2/3/5 错误与特征差异（错误 − 正确）：

| 类别 | 特征 | 正确均值 | 错误均值 | 差异 |
|---:|---|---:|---:|---:|
| 3 | `upper_left_bulge` | −0.2290 | −0.0811 | +0.1479 |
| 5 | `upper_right_bulge` | −0.3210 | −0.1839 | +0.1371 |
| 2 | `top_bottom_span_ratio` | 0.8514 | 1.0047 | +0.1533 |

这些差异支持“错误样本的左右边界开口更弱”的解释。

## 文件

| 文件 | 内容 |
|---|---|
| `summary.json` | 基线指标、错误计数、协议 |
| `oof_metrics.csv` | 基线 OOF 指标 |
| `oof_confusion.csv` | 基线 OOF 混淆矩阵 |
| `oof_predictions.npz` | OOF 预测与概率 |
| `selected_confusions.csv` | 2/3/5 有向错误计数 |
| `feature_matrix_v0_4.npz` | 54k × 35 连续特征缓存 |
| `feature_comparison_errors_vs_correct.csv` | 同类内错误/正确特征均值 |
| `cpt_support.csv` / `cpt_sparsity_summary.csv` | 基线 CPT 支持与稀疏性 |
| `figures/error_gallery_235.png` | 每个错误方向置信度最高的 8 张图 |
| `figures/reference_235.png` | 2/3/5 参考样本 |
| `figures/profile_235.png` | 归一化行位置上的左右边界与 span 剖面 |

复现：`python experiments/bayes_net/tools/run_v0_4_01_error_analysis.py`
