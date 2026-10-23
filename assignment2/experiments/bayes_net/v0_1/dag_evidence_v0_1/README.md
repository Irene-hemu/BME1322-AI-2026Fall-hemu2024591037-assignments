# DAG evidence V0.1

本实验仅使用 `feature_diagnostics_v0_1/feature_arrays.npz` 的 54,000 张训练子集和三状态离散化配置，补充候选特征关系、按数字互信息和三变量条件依赖诊断。

运行：`python experiments\bayes_net\tools\run_dag_evidence_v0_1.py`

输出 CSV 保存联合状态统计、按数字互信息和三变量条件互信息；`visualizations/` 保存连续散点图、离散联合概率热力图和互信息图。未读取验证集或官方测试集，未训练分类器，未进行自动结构学习。
