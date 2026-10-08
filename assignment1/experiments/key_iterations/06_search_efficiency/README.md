# 06 搜索效率与失败尝试

E043/E044 将一步胜点检测限制到已有棋子的局部邻域，并在威胁证明全路径复用。其正确性由跨 N/K、四方向、边界和随机等价测试验证。

渐进窗口、killer ordering、progressive width 和图防守排序没有形成稳定收益，分别因重搜、对局退步或单位节点成本过高而撤回。

原始实验：`../../archive/historical_runs/E043_local_win_scan/`、`E044_global_local_win_scan/`、`E047_aspiration_windows/` 至 `E051_graph_defense_order/`。
