# V0.4-02：特征诊断与 12 节点组合

## 目的

在 43 个候选特征（12 个 H04 + 23 个 V0.4 + 8 个曲率/斜率）上做特征级诊断，比较 12 节点组合，并通过局部替换找到最终特征集。

## 协议

- 固定 54,000 张三折 OOF，种子 `2024591037`；
- 每折独立拟合 FI-MDL/Q4/Q5 切分点；
- 特征选择阶段使用 NB（无特征边），以隔离表示效果；
- 官方测试集未使用。

## 主要结果

| 组合 | 特征 | 离散化 | Accuracy | Macro-F1 |
|---|---|---|---:|---:|
| H04 | 原 12 特征 | MDL4 | 0.8165 | 0.8133 |
| V04_C | 8 结构 + 4 split bulge | MDL4 | 0.8828 | 0.8819 |
| A_WR | 去 G，加 WR | MDL4 | 0.8980 | 0.8969 |
| A_WR | 去 G，加 WR | MDL5 | 0.9056 | 0.9046 |

43 特征 NB 的上界：MDL5 0.9303、Q5 0.9198。这说明 12 节点模型的主要限制是节点预算，而不是表示本身。

## 文件

| 文件 | 内容 |
|---|---|
| `feature_matrix_v0_4_ext.npz` | 54k × 43 连续特征 |
| `all_feature_upper_bound.csv` / `.json` | 43 特征 NB 的表示上界（非 12 节点合法模型） |
| `feature_diagnostics.csv` | 每个特征的 MI 与单特征 NB |
| `feature_diagnostics_summary.json` | 特征诊断汇总 |
| `cuts_mdl.csv` / `cuts_q4.csv` / `cuts_q5.csv` | 每折切分点 |
| `feature_set_metrics_final.csv` | 候选 12 节点组合 |
| `nested_mi_selection.csv` | 每折仅用训练折选 top-12 MI 的嵌套估计 |
| `local_set_metrics.csv` | 25 个局部替换组合 |
| `local_set_fold_metrics.csv` | 局部替换逐折结果 |
| `alpha_sensitivity.csv` | alpha 0.5/1/2 |
| `budget5_feature_recheck.csv` | 5 状态下的特征集复检 |
| `extended_matrix_summary.json` | 43 特征矩阵校验 |

复现：

```bash
python experiments/bayes_net/tools/run_v0_4_02a_feature_diagnostics.py
python experiments/bayes_net/tools/run_v0_4_02b_feature_sets.py
python experiments/bayes_net/tools/run_v0_4_02c_extended_matrix.py
python experiments/bayes_net/tools/run_v0_4_02d_local_sets.py
python experiments/bayes_net/tools/run_v0_4_02e_all_feature_upper_bound.py
python experiments/bayes_net/tools/run_v0_4_03d_budget5_sets.py
```
