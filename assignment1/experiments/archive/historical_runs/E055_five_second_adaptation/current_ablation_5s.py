"""E055 统一 5 秒消融：取消前置阶段绝对封顶，其余使用当前最终版本。"""
from gomoku_ai import GomokuAI as FinalAI

NAME = "ablation-uncapped-phases"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.tactical_cap_seconds = float("inf")
        self.vct_attack_cap_seconds = float("inf")
        self.vct_defense_cap_seconds = float("inf")
