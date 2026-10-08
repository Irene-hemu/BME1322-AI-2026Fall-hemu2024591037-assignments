"""E044 统一 5 秒消融：关闭局部精确胜点扫描，其余使用当前最终版本。"""
from gomoku_ai import GomokuAI as FinalAI

NAME = "ablation-global-win-scan"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_local_win_scan = False
