# V0.4-04：冻结模型与官方测试

## 状态

`config.json` 在读取官方测试集之前写入，状态为 `frozen_before_official_test`。测试集只在冻结后用于最终评价，`main.py` 复现同一结果。

## 冻结配置

| 项目 | 值 |
|---|---|
| 特征数 | 12 |
| 特征 | Tu、Tl、V、Ht、Hb、H、A、UL、UR、LL、LR、WR |
| 二值化阈值 | 64 |
| 离散化 | FI-MDL 变体，2–5 状态，最多 5 |
| DAG | D6-waist |
| 边 | `H→A`、`Ht→Hb`、`Tu→Ht`、`UL→WR`、`Tl→LL`、`V→H` |
| 平滑 | alpha=1.0 |
| 训练 | 官方 60,000 张 |
| 测试 | 官方 10,000 张，冻结后一次 |

## 结果

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 | Log Loss |
|---|---:|---:|---:|---:|---:|
| V0.4 Bayesian network | **0.9242** | **0.9237** | **0.9233** | **0.9234** | **0.2459** |
| Pixel Naive Bayes | 0.8433 | 0.8441 | 0.8409 | 0.8416 | 3.1528 |

OOF 参考：Accuracy 0.9157、Macro-F1 0.9149、Log Loss 0.2872（54k 三折 OOF）。

主要 2/3/5 错误：5→3 70、3→5 63、2→3 35、3→2 26、2→5 2、5→2 7。

CPT 审计（60k 拟合）：34 个父条件记录，2 个零支持类别单元，7 个低支持（<5）类别单元，194 个零子状态单元（共 1,600 个）。

## 文件

| 文件 | 内容 |
|---|---|
| `config.json` | 冻结配置与 OOF 参考 |
| `test_metrics.csv` | 两个模型的官方测试指标 |
| `test_class_metrics.csv` | 每类 P/R/F1 |
| `test_error_pairs.csv` | 有向错误对 |
| `test_confusion_bn.csv` / `test_confusion_nb.csv` | 混淆矩阵 |
| `test_predictions.npz` | 测试集预测与概率 |
| `test_summary.json` | 测试汇总 |
| `oof_validation_summary.json` | 最终模块的 OOF 校验 |
| `oof_predictions_final_module.npz` | 最终模块 OOF 预测 |
| `final_feature_states.csv` | 60k 拟合的切分点与状态计数 |
| `final_cpt_support.csv` | 每个父条件的类别支持 |
| `final_model_audit.json` | 状态、DAG、CPT 稀疏性审计 |
| `figures/` | 测试混淆矩阵与最高置信度错误图 |

## 复现

```bash
# OOF 校验（应复现 0.9157）
python experiments/bayes_net/tools/run_v0_4_04a_validate_final.py

# 官方测试（冻结后只运行一次）
python experiments/bayes_net/tools/run_v0_4_04b_official_test.py

# 审计与报告图
python experiments/bayes_net/tools/run_v0_4_05_final_audit.py
```
