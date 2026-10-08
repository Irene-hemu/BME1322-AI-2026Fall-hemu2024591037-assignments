"""E037 消融：保留 E035 双向 VCT，关闭复合风险门控与攻击着排序。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "vct-defense-before-e037"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_compound_vct_risk = False
        self.use_vct_attack_order = False
        self.vct_limit = 3
        self.opponent_vct_fraction = 0.15
