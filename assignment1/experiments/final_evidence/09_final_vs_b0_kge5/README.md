# 最终提交版对 B0：同配置同开局比较

候选：BF 修复版 F，源码前缀 4a40b816；参考：基础 B0。正式提交入口仍为 assignment1/gomoku_ai.py。

共 32 局，每步五秒，换色配对。9×9/K=4 一开局两局；9×9/K=5、11×11/K=5、15×15/K=5、13×13/K=6、15×15/K=7 各三个开局六局。

各配置的 openings 直接复制 08_bf_repair_kge5 对应 manifest，不重新随机生成；保留 quiet-v2 筛选。全部串行运行、逐局落盘、记录错误并重放棋谱。sources 中源码冻结。

status.json 为运行状态；各配置目录为棋谱与汇总；完成后生成全批 summary.json 与 report_results.md，并仅更新 report.md 的 FINAL_B0_ABSTRACT、FINAL_B0_RESULTS 两个标记区块。更新前保存 report_before_results.md。如果标记被人工删除，保留结果文件而不修改报告。

此实验比较最终版与 B0，不与修复前后 BF 的 10 胜 5 负 17 和混算，也不与旧开局批次合并。
