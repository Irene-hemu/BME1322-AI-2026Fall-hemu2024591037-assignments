# 实验与证据

正式提交为本文方法 **F**，入口为 [gomoku_ai.py](../gomoku_ai.py)。基础搜索 **B0** 提供课程搜索基线；组合方法 **BF** 是加入反击检查前的冻结组合。版本定义见[版本管理](../docs/VERSION_MANAGEMENT.md)。

| 阅读目的 | 入口 | 内容 |
| --- | --- | --- |
| 核查报告结论 | [最终证据](final_evidence/README.md) | F 对 B0 六配置比较、F 对 BF 修复比较、BF 机制消融与后续复验 |
| 理解设计与迭代 | [关键迭代](key_iterations/README.md)、[时间线](TIMELINE.md) | 问题、提出的改动、实验观察和采用决定 |
| 查看扩展方案 | [R1](refactor_candidates/R1_pruned_search/README.md)、[D1](refactor_candidates/D1_vct_defense_selection/README.md)、[X1](refactor_candidates/X1_shared_threat_state/README.md) | 结构精简、防守选择、增量状态；同目录保留 X2 关系评价和 X3 叶端 VCT |
| 复核原始过程 | [历史归档](archive/README.md)、[评测工具](../evaluation/README.md) | 源码快照、棋谱、固定题、运行参数和原始结果 |

F 对 B0 的六配置五秒换色赛取得 **28 胜 3 负 1 和，得分率 89.1%**。BF 对 B0 的历史 30 局为 22 胜 8 负，说明组合形成阶段的收益；单变量与架构组实验说明机制如何影响决策与计算。两批结果分别保留版本和开局身份。

`BF_PRE_REFACTOR_MANIFEST.json` 位于 `final_evidence/`，登记历史冻结 BF；当前提交身份以 `../FINAL_SUBMISSION.json` 为准。F 的 52 局随机对手与 24 局自对弈已完成，见[最终验收](final_evidence/10_final_validation/README.md)。

报告第 3.5 节概括方案选择，完整比较与诊断见[扩展方案详录](../docs/report/EXPLORATION_DETAILS.md)。
