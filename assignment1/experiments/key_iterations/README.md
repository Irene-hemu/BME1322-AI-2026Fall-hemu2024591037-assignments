# 关键迭代主线

这七个阶段记录基础搜索 B0 到组合方法 BF 的形成。其后通过防守反击检查形成本文方法 F；见[反击修复](../../docs/VCT_COUNTERATTACK_FIX.md)与[最终比较](../final_evidence/09_final_vs_b0_kge5/README.md)。表中的“最终决定”指该阶段的采用结果。

| 阶段 | 核心问题 | 最终决定 |
| --- | --- | --- |
| `01_baseline_search/` | 如何在统一时限内可靠搜索 | 保留迭代加深、截止时间和共享 Alpha |
| `02_forcing_moves/` | 如何避免漏掉立即战术 | 保留强制着保护与受限 VCF |
| `03_compound_evaluation/` | 独立直线评分为何漏掉交汇威胁 | 保留多方向复合评价 |
| `04_threat_space_search/` | 如何证明连续威胁及其防守 | 保留双向三值 VCT 与缓存 |
| `05_graph_candidates/` | 如何用窗口关系生成和排序候选 | 保留远距交点、复合排序和窗口图复用 |
| `06_search_efficiency/` | 如何降低证明搜索开销 | 保留局部胜点扫描，撤回四类无稳定收益优化 |
| `07_five_second_adaptation/` | 如何适配正式五秒预算并完成验证 | 冻结 BF，完成总体对局与两级消融 |

每个阶段只保留一页结论，完整源码和原始数据通过链接进入 `../archive/historical_runs/`。
