# F 自对弈：较大连珠数

批次编号：`E067_F_selfplay_large_k_5s`。9×9/K=5、11×11/K=5、13×13/K=6，每配置两个开局换色。

- 状态：完整批次已完成，共 12 局，无协议违规，逐局棋谱重放通过。
- 候选：本文方法 F，源码 SHA-256 为 `955b4ca1c1ad2819976625912a7f31b03fe822594e020fa749feb0bb5578d3eb`。
- 对手：同版本 F 的独立实例。
- 每步时限：5 秒；随机种子：4067。
- 数据：[运行配置与命令](manifest.json)、[逐手棋谱](games.json)、[原始汇总](summary.json)。

报告采用的表格与统计说明见[最终验收总入口](../../../experiments/final_evidence/10_final_validation/README.md)。自对弈须从棋谱的 `result.winner` 统计实际黑白胜负，原汇总中的 wins/losses 指 candidate 实例。

复现时使用 manifest 中记录的参数与相同源码；输出到新目录，保留本次原始结果。
