# V0.2 Bayesian Network Experiments — Closed

V0.2 已正式收尾。最终冻结模型为 D6b：H04 的 12 个特征、`T=64`、`Q=4`、`hole_count=0/1/2+`、`alpha=1.0`。本次文档整理未修改模型和历史实验结果。

主要入口：

- [阶段报告](V0_2_stage_report.md)
- [最终 12 特征图鉴](feature_atlas/feature_atlas.md)
- [最终模型选择](final_model_selection/README.md)
- [最终诊断](final_diagnostics/README.md)

研究链条：

1. [V0.2-01 表示缺陷诊断](representation_diagnostics/README.md)
2. [V0.2-02 候选特征池](feature_pool_diagnostics/README.md)
3. [V0.2-03 Feature-NB](feature_nb_supervised/README.md)
4. [V0.2-04 增量与形态特征](feature_nb_incremental/README.md)
5. [V0.2-05 DAG 结构](dag_structure_study/README.md)
6. [最终模型选择](final_model_selection/README.md)

7. [最终诊断](final_diagnostics/README.md)

阶段总报告见 [V0_2_stage_report.md](V0_2_stage_report.md)。修复后的实验统一使用 `hole_count=0/1/2+`；修复前结果仅保留作审计背景。
