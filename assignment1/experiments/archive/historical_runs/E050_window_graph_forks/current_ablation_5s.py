"""E050/E054 统一 5 秒消融：改回逐点试下威胁生成，其余使用当前最终版本。"""
from gomoku_ai import GomokuAI as FinalAI

NAME = "ablation-no-window-graph"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_window_graph_forks = False
        self.use_window_graph_details = False
