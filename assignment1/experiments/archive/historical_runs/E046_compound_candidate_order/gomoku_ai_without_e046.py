"""E046 消融：候选排序不使用第二强方向支持。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e045-without-compound-order"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_compound_candidate_order = False
