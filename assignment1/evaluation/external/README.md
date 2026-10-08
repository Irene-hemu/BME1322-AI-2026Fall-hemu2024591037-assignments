# 外部工具接入

外部工具只服务于离线评测，不得被 `gomoku_ai.py` 导入或在提交时参与落子。

## OpenSpiel MNK

OpenSpiel 的 `mnk` 支持 `m`（列数）、`n`（行数）和 `k`（连子数）；其源码以“至少 K 连”为胜，和本项目的长连获胜规则一致。`open_spiel_check.py` 将本项目保存的棋谱逐步送入 OpenSpiel，以比较终局与胜者。

安装是可选的，使用独立环境并记录版本：

```powershell
python -m pip install open_spiel
python assignment1/evaluation/external/open_spiel_check.py assignment1/evaluation/runs/E002_C01/games.json
```

若未安装，检查脚本会清晰退出，主评测套件仍可运行。

## GUI 中使用 OpenSpiel MCTS

`open_spiel_mcts_ai.py` 是可直接对弈的外部适配器。启动 GUI 后，在黑棋或白棋一栏点击“OpenSpiel MCTS”，再点击“新开一局”即可。它使用高预算固定模拟次数：`N≤9` 为 2,000 次、`N≥10` 为 400 次，每次叶节点评估使用 4 条随机 rollout。这个外部观察工具不受 GUI 的“每步秒数”限制，单步可能需要数秒；项目自身 AI 仍受时限校验。
