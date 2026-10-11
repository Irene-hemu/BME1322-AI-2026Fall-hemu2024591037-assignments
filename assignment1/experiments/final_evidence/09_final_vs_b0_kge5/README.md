# 最终提交版对 B0：同配置同开局比较

候选：本文方法 F，源码前缀 4a40b816；参考：基础 B0。正式提交入口仍为 assignment1/gomoku_ai.py。

共 32 局，每步五秒，换色配对。9×9/K=4 一开局两局；9×9/K=5、11×11/K=5、15×15/K=5、13×13/K=6、15×15/K=7 各三个开局六局。

各配置的 openings 直接复制 08_bf_repair_kge5 对应 manifest，不重新随机生成；保留 quiet-v2 筛选。全部串行运行、逐局落盘、记录错误并重放棋谱。sources 中源码冻结。

本批已完成，结果为 **28 胜 3 负 1 和，得分率 89.1%，协议违规 0 项**。全批结果见 [summary.json](summary.json)，分配置阅读表见 [report_results.md](report_results.md)；各配置目录保留棋谱、汇总和 manifest。正文表格由这六组汇总核对。`report_before_results.md` 是当时的编辑备份。

此实验比较最终版与 B0，不与修复前后 BF 的 10 胜 5 负 17 和混算，也不与旧开局批次合并。
