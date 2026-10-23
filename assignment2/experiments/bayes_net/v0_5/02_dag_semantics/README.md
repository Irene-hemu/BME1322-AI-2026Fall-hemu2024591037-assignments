# 02 DAG 语义分析与固定配置 OOF

## 目的

V0.5 的 12 个特征和 6 条边都是**手工设计**的，不使用 pgmpy/bnlearn，也不做任何结构搜索。本阶段只做两件事：

1. 解释每条手工边为什么在特征语义和数字结构上成立；
2. 在固定 12 特征、固定 6 边、固定 Laplace 平滑下做三折 OOF，并用同特征的 D0（无特征边）消融量化结构的贡献。

条件互信息（CMI）只作为**支持性证据**，不用于选择边。它说明“给定类别后，这对特征仍有依赖”，不说明方向，也不保证分类提升。

## 六条手工边

| 边 | 语义/逻辑解释 | 训练折 CMI 均值 |
|---|---|---:|
| `largest_hole_centroid_y → endpoint_bottom_share` | 孔洞位置决定下端点的含义：9 的上环配长下尾，4 的中部小孔配自由下笔。 | 0.1454 |
| `upper_left_bulge → waist_ratio` | 3 的左上内凹与 5 的左上轮廓不同，因此中部宽度的期望不同。 | 0.0859 |
| `left_vertical_coverage → lower_right_bulge` | 左侧连续笔画（0/6/8）与开放左侧（3/5/7）对右下轮廓的解释不同。 | 0.0516 |
| `left_vertical_coverage → horizontal_runs_bottom` | 左侧是否连续会改变底部扫描穿过的前景段数。 | 0.0566 |
| `vertical_runs_middle → largest_hole_centroid_y` | 中部竖直连续性决定上半环是否可能闭合。 | 0.0495 |
| `waist_ratio → lower_left_bulge` | 3 与 5 的腰部收窄不同，因此左下边界偏移的期望不同。 | 0.0445 |

这些边是**概率分解约定**，不是因果断言；方向按“更全局/更上游的测量 → 更局部/更下游的测量”书写，便于解释和 CPT 估计。

## 固定配置 OOF

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| D0（12 特征，无特征边） | 0.9246 | — | 0.2978 |
| D6（12 特征，6 条手工边） | **0.9321** | **0.9317** | **0.2396** |

逐折：

| 折 | D6 Acc | D6 Macro-F1 | D6 Log Loss | D0 Acc | D0 Log Loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9316 | 0.9312 | 0.2453 | 0.9243 | 0.2967 |
| 1 | 0.9314 | 0.9309 | 0.2377 | 0.9249 | 0.2983 |
| 2 | 0.9335 | 0.9329 | 0.2359 | 0.9245 | 0.2985 |

D6 相对 D0：Accuracy +0.75 点，Log Loss −0.058。结构改善的主要是概率质量，准确率提升较小，这与“表示优先、结构次之”的结论一致。

与 V0.4 固定配置 OOF（0.9157 / 0.9149 / 0.2872）相比：Accuracy +1.64 点，Macro-F1 +1.63 点，Log Loss −0.048。McNemar：修对 2,264、改错 1,374，χ²=217.24。

官方测试集不参与本阶段；测试结果见 `04_official_test/`。

## 文件

| 文件 | 内容 |
|---|---|
| `run_v0_5_02_dag_semantics.py` | 固定配置 OOF + 每条边的语义与 CMI 分析 |
| `oof_predictions.npz` | 54k 固定配置 OOF 的 pred/proba（含 D0） |
| `fold_metrics.csv` | 每折 D6/D0 指标 |
| `oof_confusion.csv` | D6 OOF 混淆矩阵 |
| `edge_semantics.csv` | 每条边的语义解释与三折 CMI |
| `summary.json` | 协议、固定特征/边、OOF、McNemar |
| `config.json` | 本阶段固定协议 |

## 复现

```bash
python experiments/bayes_net/v0_5/02_dag_semantics/run_v0_5_02_dag_semantics.py
```
