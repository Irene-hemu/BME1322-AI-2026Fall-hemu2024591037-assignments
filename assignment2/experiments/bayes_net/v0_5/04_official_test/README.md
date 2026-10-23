# 04 官方测试（冻结后一次）

## 协议

`03_final_model/config.json` 标记为 `frozen_before_official_test` 后，在全部 60,000 张官方训练图像上拟合一次，在 10,000 张官方测试图像上评估一次。测试结果没有用于修改特征、DAG、状态数或平滑参数。

最终配置是手工设计的 12 特征、6 边、MDL5、Laplace alpha=1。实现审计修正了可选 backoff 变体的边缘归一化 bug 后，最终配置重新评估了一次；下表数字来自修正后的最终配置。该修正没有改变最终配置的特征或 DAG。

## 结果

| 指标 | V0.4 | V0.5 |
|---|---:|---:|
| Accuracy | 0.9242 | **0.9396** |
| Macro Precision | 0.9237 | **0.9389** |
| Macro Recall | 0.9233 | **0.9389** |
| Macro F1 | 0.9234 | **0.9389** |
| Log Loss | 0.2459 | **0.2051** |
| Test errors | 758 | **604** |

相对 V0.4：Accuracy +1.54 点，Macro-F1 +1.55 点，Log Loss −0.041。

## 错误对变化

| 方向 | V0.4 | V0.5 | 变化 |
|---|---:|---:|---:|
| 5→3 | 70 | 40 | −30 |
| 3→5 | 63 | 36 | −27 |
| 2→3 | 35 | 18 | −17 |
| 3→2 | 26 | 10 | −16 |
| 4→9 | 35 | 26 | −9 |
| 9→8 | 16 | 6 | −10 |
| 9→7 | 15 | 23 | +8 |
| 6→0 | 7 | 22 | +15 |

剩余最大错误：5→3 40、3→5 36、7→9 35、4→9 26、9→4 25、2→8 24、9→7 23、6→0 22、8→9 22。

## CPT 审计

| 指标 | V0.4 | V0.5 |
|---|---:|---:|
| 父条件记录数 | 34 | 36 |
| 零支持类别单元 | 2 | 7 |
| 低支持（<5）类别单元 | 7 | 21 |
| 零子状态单元 | 194 / 1,600 | 280 / 1,800 |

V0.5 的原始稀疏性更高，原因是 12 个节点全部使用 5 状态，且 `left_vertical_coverage` 是两个节点的 5 状态父节点。最终模型固定使用 Laplace 平滑；backoff 只作为灵敏度分析，不用于最终模型。

## 文件

| 文件 | 内容 |
|---|---|
| `test_metrics.csv` | 总体指标 |
| `test_class_metrics.csv` | 每类 P/R/F1/support |
| `test_confusion_bn.csv` | 10×10 混淆矩阵 |
| `test_error_pairs.csv` | 与 V0.4 的定向错误对变化 |
| `test_summary.json` | 指标、V0.4 对照、CPT 审计、主要错误 |
| `final_feature_states.csv` | 60k 拟合的切分点、状态计数 |
| `final_cpt_support.csv` | 每个父条件的类别支持与零计数 |
| `figures/test_confusion_bn.png` | 混淆矩阵图 |
| `figures/test_errors_bn.png` | 最高置信度错误图 |

## 复现

```bash
python experiments/bayes_net/v0_5/04_official_test/run_v0_5_04_official_test.py
```

`main.py` 会用同一冻结配置重新拟合并评估，复现 0.9396；这属于确定性复现，不是新的模型选择。
