# Failure analysis V0.1

三折 OOF 失败分析。每折训练部分独立拟合手工特征三分位数阈值和 CPT；Pixel-NB 使用 threshold=64、alpha=0.01。未使用官方测试集，未进行优化。运行：`python experiments\bayes_net\tools\run_failure_analysis_v0_1.py`。