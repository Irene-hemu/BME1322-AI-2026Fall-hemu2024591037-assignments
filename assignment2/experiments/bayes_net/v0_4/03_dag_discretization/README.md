# V0.4-03：DAG、状态预算与 CPT 稀疏性

## 目的

固定最终 12 节点特征集 A_WR，比较人工 DAG、MDL 状态预算和 Laplace 平滑系数，并在准确率与 CPT 稀疏性之间选择结构。

## 协议

- 固定 54,000 张三折 OOF，种子 `2024591037`；
- 每折独立拟合 FI-MDL 切分点；
- 每个特征最多一个特征父节点，Y 始终为根；
- 官方测试集未使用。

## 主要结果

DAG 对照（MDL5，alpha=1.0，代表结构）：

| DAG | 边数 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|---:|
| D0_NB | 0 | 0.9056 | 0.9046 | 0.3561 |
| D6_waist | 6 | 0.9157 | 0.9149 | 0.2872 |
| D8_plus_waist | 8 | 0.9156 | 0.9148 | 0.2839 |
| D8_bottom | 8 | 0.9162 | 0.9154 | 0.2845 |

4 状态下的完整 18-DAG 结果见 `dag_metrics.csv`。

选择 D6-waist：与 8 边结构相差约 0.05 点，但父条件更少、CPT 更稀疏风险更低。

状态预算（D6-waist）：

| 预算 | Accuracy | Macro-F1 | Log Loss |
|---:|---:|---:|---:|
| 3 | 0.8917 | 0.8907 | 0.3499 |
| 4 | 0.9060 | 0.9051 | 0.3115 |
| 5 | 0.9157 | 0.9149 | 0.2872 |

最终 CPT 审计（60k 拟合）：34 个父条件记录，2 个零支持类别单元，7 个低支持（<5）类别单元，194 个零子状态单元；Laplace alpha=1.0。

## 文件

| 文件 | 内容 |
|---|---|
| `conditional_mi_pairs.csv` | 12 节点两两 CMI |
| `conditional_mi_summary.json` | CMI 摘要 |
| `dag_metrics.csv` / `dag_fold_metrics.csv` | 18 个 DAG 的 OOF 与逐折结果 |
| `dag_selected_confusions.csv` | 2/3/5 有向错误 |
| `dag_cpt_sparsity.csv` / `dag_cpt_support.csv` | 各 DAG 的 CPT 支持与稀疏性 |
| `dag_alpha_sensitivity.csv` | 最优 DAG 的 alpha 敏感性 |
| `state_budget_alpha_metrics.csv` | 状态预算 × alpha |
| `state_budget_alpha_sparsity.csv` | 对应稀疏性 |
| `budget5_feature_recheck.csv` | 5 状态下的特征集复检 |

复现：

```bash
python experiments/bayes_net/tools/run_v0_4_03a_dag_cmi.py
python experiments/bayes_net/tools/run_v0_4_03b_dag_study.py
python experiments/bayes_net/tools/run_v0_4_03c_state_budget.py
python experiments/bayes_net/tools/run_v0_4_03d_budget5_sets.py
```
