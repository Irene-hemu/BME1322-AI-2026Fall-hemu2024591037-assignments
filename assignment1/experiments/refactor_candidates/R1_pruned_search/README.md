# R1：收敛搜索路径

从冻结版 BF 复制而来，目标是先减少维护负担，再判断重构是否损失棋力。

本候选移除了六组默认关闭且没有稳定收益的遗留分支：PVS、aspiration window、killer ordering、渐进缩宽、图防守排序和对称置换表。保留了当前默认路径上的窗口评估、缺两子窗口图、VCF/VCT、对手 VCT 防守、迭代加深、候选排序、局部胜点扫描与自适应时间保留。

比较对象固定为 `experiments/final_evidence/01_baseline_comparison/baselines/BF_current_hybrid.py`。R1 通过战术、协议和限时对弈复核前，不替换正式提交文件 `gomoku_ai.py`。
