# X1-S：共享增量威胁状态

本候选从冻结的 `assignment1/gomoku_ai.py` 复制。搜索策略、候选集规则和
评估公式不变；实验只将 K 长窗口统计、残余双空点图和窗口评分接入可回退状态。

验证命令：

```powershell
python assignment1/evaluation/validate_x1_shared_state.py
```

该验证在四组 `(N, K)` 上生成 25 个随机局面，并连续落子。每个状态同时用增量
状态和原始全盘扫描计算局面评分、残余窗口图，二者必须完全相同。
