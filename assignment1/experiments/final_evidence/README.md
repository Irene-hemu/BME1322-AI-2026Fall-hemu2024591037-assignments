# 实验结果与复现入口

报告中的三个版本固定为：**B0 基础搜索、BF 组合方法、F 本文方法**。正式 AI 为 `assignment1/gomoku_ai.py`，完整身份见[提交清单](../../FINAL_SUBMISSION.json)。目录编号沿用原实验记录；下表按报告阅读顺序组织。

## 最终方法与主要实验

| 实验名称 | 回答的问题 | 主要结果 | 正文位置 |
| --- | --- | --- | --- |
| [F 最终验收：随机对手与自对弈](10_final_validation/README.md) | 提交方法能否稳定运行，并适应不同规则 | 随机 100 局全胜；自对弈 24 局；无协议违规 | 3.3 |
| [F 与基础搜索 B0：六配置整体比较](09_final_vs_b0_kge5/README.md) | 完整设计带来怎样的对局效果 | 32 局，28 胜 3 负 1 和，得分率 89.1% | 3.3 |
| [BF 单变量消融：机制如何影响决策与计算](03_module_ablation/README.md) | 评价、排序、窗口图与计算优化各起什么作用 | 11 项开关；落点、完整深度与重复检查量 | 3.4 |
| [BF 架构组比较：模块配合与计算分配](04_architecture_ablation/README.md) | 同时调整相关机制会怎样 | 五组比较，保留完整对局和性能记录 | 3.5 |
| [F 与 BF：防守反击改进](08_bf_repair_kge5/README.md) | 加入防守方反击后如何变化 | 六配置同开局换色比较，配合反击回归案例 | 4.1 |

报告图 4 的复合评价案例来自 [E032 六局续弈](../archive/historical_runs/E032_compound_eval/ablation.json)；图 5 的连续反击来自[可复核棋谱](../../tests/test_vct_counterattack.py)。

## 设计演进与扩展研究

| 实验名称 | 用途 |
| --- | --- |
| [BF 与 B0：组合形成阶段的整体比较](01_baseline_comparison/README.md) | 历史 30 局 22 胜 8 负，记录组合方法的形成 |
| [战术与随机基线的历史验证](02_tactical_and_random_validation/README.md) | 保留早期验收、题集与判据演进 |
| [D1：多个可行防守的选择](05_vct_defense_audit/README.md) | 研究通过验证后继续比较候选的作用 |
| [F 初期批次：开局方法研究](06_final_algorithm_study/README.md) | 保存较早开局批次与复盘 |
| [F quiet-v2：开局筛查后的复验](07_final_quiet_v2/README.md) | 保存独立复验与单变量记录 |
| [R1、D1、X 系列：方案比较详录](../../docs/report/EXPLORATION_DETAILS.md) | 完整方案定义、结果与设计取舍 |

## 如何复核

各批次的 `manifest.json` 保存实际命令、源码哈希、预算、种子与开局；`games.json` 保存逐手棋谱；`summary.json` 保存机器可读汇总。先查对应 README 的版本与统计口径，再沿链接检查原始文件。最终验收的自对弈表按实际黑白胜负统计。

历史源码与结果保留原身份。旧 BF 战术标签的后续解释见[反击修复](../../docs/VCT_COUNTERATTACK_FIX.md)，当前 F 的完整验收集中在第一行入口。
