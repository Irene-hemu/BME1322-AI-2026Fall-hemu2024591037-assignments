# 01 基础搜索与评测基线

早期版本建立课程协议、固定深度 Alpha–Beta、K 窗口评价和邻域候选。E006–E008 随后加入迭代加深、统一截止时间与根节点共享 Alpha，解决预算利用不足的问题。

E008 在固定树上保持值与着法一致，同时显著减少节点。最终总体对照使用真实历史提交冻结的 B0，见 `../../final_evidence/01_baseline_comparison/`。

原始实验：`../../archive/historical_runs/E006_iterative_search/`、`E007_time_budget/`、`E008_root_alpha/`。
