# 03 最终模型（冻结）

## 内容

V0.5 的 12 个特征、6 条边和 Laplace 平滑都是手工设计并在评估前固定的：

- 12 特征：`endpoint_bottom_share`、`vertical_runs_middle`、`endpoint_mean_y`、`left_vertical_coverage`、`waist_ratio`、`lower_right_bulge`、`upper_left_bulge`、`horizontal_runs_bottom`、`upper_horizontal_gradient_share`、`largest_hole_centroid_y`、`upper_right_slope`、`lower_left_bulge`；
- DAG 6 条边：Hcy→Ebs、UL→WR、Lvc→LR、Lvc→Hb、V→Hcy、WR→LL；
- MDL5，alpha=1.0，backoff=0；
- 状态数：12 个连续特征均为 5。

`config.json` 的状态为 `frozen_before_official_test`，在任何测试集读取之前写入。`run_v0_5_03a_freeze.py` 只写配置，不做任何选择。

## 固定配置 OOF

| 折 | Accuracy | Macro-F1 | Log Loss | D0 Acc | D0 Log Loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9316 | 0.9312 | 0.2453 | 0.9243 | 0.2967 |
| 1 | 0.9314 | 0.9309 | 0.2377 | 0.9249 | 0.2983 |
| 2 | 0.9335 | 0.9329 | 0.2359 | 0.9245 | 0.2985 |
| 汇总 | **0.9321** | **0.9317** | **0.2396** | **0.9246** | **0.2978** |

OOF 是固定配置的开发估计；唯一未参与设计循环的估计是官方测试 0.9396。

## 错误变化（固定配置 OOF，V0.4 → V0.5）

`5→3` 366→213、`3→5` 310→177、`2→3` 157→82、`3→2` 199→118、`4→9` 213→150、`9→4` 150→125；`7→4` 83→124、`9→7` 119→163、`7→9` 158→183。总体上 54k OOF 错误减少约 1.65 个百分点，但 7/9 方向有回退。

## 提交模块一致性

`module_fold0_check.npz` 记录了 `src/bayes_net_v0_5.py` / `bayes_net.py` 在第 0 折上的预测。它与矩阵管线的预测逐样本完全一致（18,005 张，0 个分歧），说明提交文件和实验口径没有偏差。

## 文件

| 文件 | 内容 |
|---|---|
| `config.json` | 冻结配置 |
| `run_v0_5_03a_freeze.py` | 写入冻结配置 |
| `run_v0_5_03b_oof_validate.py` | 固定配置 OOF 与错误分析 |
| `oof_predictions.npz` | OOF 预测 |
| `oof_summary.json` | OOF 指标、错误对变化、McNemar |
| `oof_confusion.csv` | OOF 混淆矩阵长表 |
| `error_pairs.csv` | 定向错误对 V0.4/V0.5 对照 |
| `module_fold0_check.npz` | 模块与矩阵管线一致性检查 |

## 复现

```bash
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03a_freeze.py
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03b_oof_validate.py
```
