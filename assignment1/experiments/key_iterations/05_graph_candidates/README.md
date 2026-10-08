# 05 窗口图与候选生成

图论视角把可获胜 K 窗口视为约束集合：共享关键空点的窗口形成交汇，缺两子窗口可用于识别双威胁结构。E038 将远距多方向交点加入根候选，E046 用第二强方向支持排序，E050/E054 用窗口图复用 fork 与 VCT 明细。

统一五秒实验中，关闭复合候选排序后同深度节点约增加 45%；架构组消融中关闭候选层的重型题节点增至 6,555。

原始实验：`../../archive/historical_runs/E038_remote_intersections/`、`E046_compound_candidate_order/`、`E050_window_graph_forks/`、`E054_window_graph_details/`。
