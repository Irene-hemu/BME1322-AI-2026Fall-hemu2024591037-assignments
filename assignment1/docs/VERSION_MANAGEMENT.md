# 算法版本管理

## 统一名称

| 正文名称 | 代号 | 身份 |
| --- | --- | --- |
| 基础搜索 | B0 | 固定深度 Alpha–Beta、K 长窗口评价、邻域候选；哈希前缀 `24f62a62` |
| 组合方法 | BF | 迭代加深、复合评价、窗口图和受限威胁搜索的历史冻结组合；`d2ce455e` |
| 本文方法 | F | 在 BF 上加入防守反击检查；对弈快照 `4a40b816`，当前提交 `955b4ca1` |

F 的两个文件仅在测试用 `_minimax_value` 的递归层数参数上不同，生产决策路径一致，完整哈希见 `../FINAL_SUBMISSION.json`。正文中的“本文方法”“正式提交”均指 F；历史材料中的“当时最终版”按该批源码哈希识别。R1、D1、X1、X2、X3 保留方案代号，对照对象随批次注明。

## 文件组织

| 类型 | 位置 | 使用规则 |
| --- | --- | --- |
| 唯一正式提交 | `assignment1/gomoku_ai.py` | 本文方法 F；教师直接加载此文件 |
| 提交身份 | `assignment1/FINAL_SUBMISSION.json` | 完整源码哈希与冻结副本位置 |
| 基础与历史基线 | `experiments/final_evidence/01_baseline_comparison/baselines/` | B0 和旧 BF，保留原样 |
| 研究候选 | `experiments/refactor_candidates/` | R1、D1、X1、X2、X3；未经选择不替换正式入口 |
| 其他冻结参考 | `experiments/frozen_references/` | 特定历史实验的参考源码 |
| 逐轮探索归档 | `experiments/archive/historical_runs/` | 保留改动动机、源码、失败尝试与结果 |
| 每批实验快照 | `experiments/final_evidence/08_bf_repair_kge5/sources/`、`09_final_vs_b0_kge5/sources/` | 本批只加载冻结副本，不随正式源码修改而变动 |

所有实验注明 candidate/reference、源码哈希、开局、预算和种子。08 比较修复前后，09 比较提交版与 B0，结果不可混算。09 逐配置复制 08 已保存的开局，保持棋色交换和样本完全一致。

此文件描述本地文件组织；Git 提交与推送是另一步操作。存在未提交或未跟踪文件时，不代表 GitHub 已收到这些改动。
