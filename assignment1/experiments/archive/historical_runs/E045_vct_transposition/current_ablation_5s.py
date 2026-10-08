"""E045 统一 5 秒消融：关闭 VCT 子树置换表，其余使用当前最终版本。"""
from gomoku_ai import GomokuAI as FinalAI

NAME = "ablation-no-vct-tt"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_vct_transposition = False
