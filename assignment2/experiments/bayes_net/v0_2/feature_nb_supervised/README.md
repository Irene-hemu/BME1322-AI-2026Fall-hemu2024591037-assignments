# V0.2-03 有监督离散化与 Feature-NB

本阶段固定空间优先、结构优先和混合三套组合，比较 Q=2/3/4 的分位数与有限监督切分。使用固定 54,000 张训练子集和相同三折 OOF；每折切分点只在训练折拟合。共 18 组，不研究 DAG。

| 组合/方法 | Q | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|---:|
| spatial/quantile | 4 | 0.4845 | 0.4650 | 1.5916 |
| mixed/quantile | 4 | 0.6937 | 0.6873 | 0.9137 |
| structure/quantile | 4 | 0.7516 | 0.7461 | 0.8108 |
| structure/supervised | 4 | 0.7468 | 0.7412 | 0.8265 |

结构特征组合表现最好；监督切分没有稳定超过分位数切分。信息增益优化的是单特征类别关联，整体 Feature-NB 还受联合对数证据、状态覆盖和 Laplace 平滑影响。

| 文件 | 内容 |
|---|---|
| `config.json` | 组合、Q、切分方法和协议 |
| `metrics_oof.csv` | 18 组 pooled OOF 指标及类别 Recall |
| `fold_metrics.csv` | 逐折指标 |
| `confusion_*.csv` | 混淆矩阵 |
| `summary.json` | 汇总和限制 |

复现入口为 `run_feature_nb_supervised_v0_2_03.py`。该阶段没有选择最终 DAG。

## 完整组合配置

三组固定特征如下。

**spatial（9）**：`z3x3_11_density,z3x3_12_density,z3x3_13_density,z3x3_21_density,z3x3_22_density,z3x3_23_density,aspect_ratio,horizontal_centroid,vertical_centroid`。

**structure（10）**：`global_horizontal_gradient_share,upper_horizontal_gradient_share,lower_horizontal_gradient_share,vertical_runs_middle,horizontal_runs_top,horizontal_runs_bottom,hole_count,largest_hole_bbox_ratio,longest_horizontal_run,longest_vertical_run`。

**mixed（9）**：`z3x3_22_density,z3x3_13_density,aspect_ratio,upper_horizontal_gradient_share,lower_horizontal_gradient_share,hole_count,largest_hole_bbox_ratio,vertical_runs_middle,longest_vertical_run`。

每组组合分别使用 `quantile`、`supervised_entropy`，并分别设 `Q=2,3,4`，共 18 组：`{spatial,structure,mixed} × {quantile,supervised_entropy} × {Q2,Q3,Q4}`。Feature-NB 使用 `alpha=1.0`。监督熵切分在训练折内从 5%–95% 的 19 个候选分位点中选信息增益最大者，最小状态比例为 5%，最多切至 Q 个状态；没有完整 Fayyad-Irani MDL 停止项。每折切分点见 `cutpoints.csv`。
