# 本文方法 F：最终随机与自对弈验收

四个批次均已按 manifest 的计划局数完成，使用当前提交源码 `955b4ca1…`，每步五秒。共 100 局随机对手对局与 24 局自对弈，全部无协议违规，全部棋谱的 `replay_verified` 为真。报告第 3.3 节采用这些结果。

## 随机对手

| 配置 | 验收用途 | 局数 | F 胜 / 负 / 和 | 平均每步时间 |
| --- | --- | ---: | --- | ---: |
| 5×5，K=3 | 主验收 | 20 | 20 / 0 / 0 | 0.00112 s |
| 9×9，K=4 | 主验收 | 20 | 20 / 0 / 0 | 0.98290 s |
| 7×7，K=3 | 补充配置（20 局复验） | 20 | 20 / 0 / 0 | 0.00203 s |
| 11×11，K=5 | 补充配置（20 局复验） | 20 | 20 / 0 / 0 | 2.74349 s |
| 15×15，K=7 | 补充配置（20 局复验） | 20 | 20 / 0 / 0 | 3.84135 s |

主验收：[E067 运行配置](../../../evaluation/runs/E067_F_vs_random_20each/manifest.json)、[汇总](../../../evaluation/runs/E067_F_vs_random_20each/summary.json)、[棋谱](../../../evaluation/runs/E067_F_vs_random_20each/games.json)。

补充配置：[E069 运行配置](../../../evaluation/runs/E069_F_vs_random_20each_k357/manifest.json)、[汇总](../../../evaluation/runs/E069_F_vs_random_20each_k357/summary.json)、[棋谱](../../../evaluation/runs/E069_F_vs_random_20each_k357/games.json)。

## 自对弈

| 批次 | 配置 | 局数 | 黑胜 / 白胜 / 和棋 | 平均对局长度（手） |
| --- | --- | ---: | --- | ---: |
| E067 | 9×9，K=5 | 4 | 0 / 2 / 2 | 60 |
| E067 | 11×11，K=5 | 4 | 1 / 1 / 2 | 77.25 |
| E067 | 13×13，K=6 | 4 | 0 / 2 / 2 | 121.5 |
| E068 | 9×9，K=4 | 4 | 4 / 0 / 0 | 11 |
| E068 | 11×11，K=5 | 4 | 4 / 0 / 0 | 24 |
| E068 | 13×13，K=6 | 4 | 0 / 0 / 4 | 169 |

表格按 games.json 的 `result.winner` 统计实际黑白胜负。原 summary.json 中 wins/losses 按 candidate 实例统计，不能直接当作黑白胜负。长度采用 `result.moves`，包含预置落子，两批分别展示。

E067：[运行配置](../../../evaluation/runs/E067_F_selfplay_large_k_5s/manifest.json)、[原汇总](../../../evaluation/runs/E067_F_selfplay_large_k_5s/summary.json)、[棋谱](../../../evaluation/runs/E067_F_selfplay_large_k_5s/games.json)。

E068：[运行配置](../../../evaluation/runs/E068_F_selfplay_k456_5s/manifest.json)、[原汇总](../../../evaluation/runs/E068_F_selfplay_k456_5s/summary.json)、[棋谱](../../../evaluation/runs/E068_F_selfplay_k456_5s/games.json)。

[按棋色整理的数据](summary.json)保存本表统计与批次身份。B0/BF 的历史随机验收仍保存在 [E063](../../../evaluation/runs/E063_BF_B0_vs_random_20each/)，用于回顾版本演进。
