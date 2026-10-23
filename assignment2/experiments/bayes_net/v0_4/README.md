# V0.4：上下开口方向特征与 DAG/离散化迭代

V0.4 是 V0.3 之后的实验阶段。研究假设是：V0.2 的 U/L 特征把左右边界偏差合并成一个标量，导致 2/3/5 的上下开口方向表示不足。

## 最终模型

- 12 节点：Tu、Tl、V、Ht、Hb、H、A、UL、UR、LL、LR、WR；
- T=64；
- FI-MDL 2–5 状态（最终 11 个连续特征均为 5 状态，H 为 3 状态）；
- alpha=1.0；
- D6-waist 六条边：`H→A`、`Ht→Hb`、`Tu→Ht`、`UL→WR`、`Tl→LL`、`V→H`。

## 关键结果

| 模型 | 数据 | Accuracy | Macro-F1 | Log Loss |
|---|---|---:|---:|---:|
| V0.2 D6b | 官方测试 10k | 0.8199 | 0.8171 | 0.5663 |
| V0.4 冻结配置 | 54k 三折 OOF | 0.9157 | 0.9149 | 0.2872 |
| V0.4 最终模型 | 官方测试 10k | **0.9242** | **0.9234** | **0.2459** |
| Pixel-NB | 官方测试 10k | 0.8433 | 0.8416 | 3.1528 |

2/3/5 主要错误对（V0.2 → V0.4）：`2→3 177→35`、`3→2 169→26`、`3→5 98→63`、`5→3 114→70`、`2→5 69→2`、`5→2 75→7`。

## 目录

| 目录 | 内容 |
|---|---|
| `01_error_analysis/` | H04+D6b+FI-MDL 基线复现、2/3/5 错误图、轮廓剖面、错误/正确特征对比 |
| `02_feature_study/` | 43 个候选特征、MI 诊断、12 节点组合、局部替换、曲率候选、5 状态复检 |
| `03_dag_discretization/` | CMI、18 个 DAG 对照、状态预算 3/4/5、alpha 0.5/1/2、CPT 稀疏性 |
| `04_final_model/` | 冻结配置、官方测试、每类指标、混淆矩阵、最终审计 |
| `05_threshold_sensitivity/` | 冻结后 T=64/96/128 的 OOF 敏感性检查；T=128 不显著，保留 T=64 |
| `06_dag_edge_ablation/` | DAG 单边加入、逐边删除、方向反转、2/3/5 翻转样例 |
| `visualizations/` | DAG 图等辅助图 |

详细研究叙述见 [V0_4_stage_report.md](V0_4_stage_report.md)。课程最终报告见 [report.md](../../../report.md)。

## 复现

```bash
# 1. 基线复现与 2/3/5 错误分析（54k，三折 OOF）
python experiments/bayes_net/tools/run_v0_4_01_error_analysis.py

# 2. 候选特征与特征组合
python experiments/bayes_net/tools/run_v0_4_02a_feature_diagnostics.py
python experiments/bayes_net/tools/run_v0_4_02b_feature_sets.py
python experiments/bayes_net/tools/run_v0_4_02d_local_sets.py
python experiments/bayes_net/tools/run_v0_4_02e_all_feature_upper_bound.py

# 3. DAG、离散化与稀疏性
python experiments/bayes_net/tools/run_v0_4_03a_dag_cmi.py
python experiments/bayes_net/tools/run_v0_4_03b_dag_study.py
python experiments/bayes_net/tools/run_v0_4_03c_state_budget.py

# 4. 最终模块 OOF 校验
python experiments/bayes_net/tools/run_v0_4_04a_validate_final.py

# 5. 官方测试（冻结后仅运行一次）
python experiments/bayes_net/tools/run_v0_4_04b_official_test.py

# 6. 审计与报告图
python experiments/bayes_net/tools/run_v0_4_05_final_audit.py

# 7. 冻结后阈值敏感性（T=64/96/128，仅 OOF）
python experiments/bayes_net/tools/run_v0_4_05_threshold_sensitivity.py

# 8. DAG 边级消融与方向研究（仅 OOF）
python experiments/bayes_net/tools/run_v0_4_06_dag_edge_ablation.py
```

## 数据与泄露控制

- 开发使用固定 54,000 张训练子集的三折 OOF，种子 `2024591037`；
- 特征定义不含标签；
- 离散化切分点和 CPT 只由训练折拟合；
- 官方测试集在 `04_final_model/config.json` 冻结后只用于最终评价；`main.py` 复现同一冻结结果；
- 冻结后补充了 T=96/128 的 OOF 敏感性检查（`05_threshold_sensitivity/`），差异不显著，因此未更改模型；
- OOF 0.9157 与测试 0.9242 的差异方向符合“最终模型用 60k 训练”的预期。
