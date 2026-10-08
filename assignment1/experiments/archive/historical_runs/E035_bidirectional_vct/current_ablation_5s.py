"""E035 统一 5 秒消融：关闭对手 VCT 防守，其余使用当前最终版本。"""
from gomoku_ai import GomokuAI as FinalAI

NAME = "ablation-no-opponent-vct-defense"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_opponent_vct_defense = False
