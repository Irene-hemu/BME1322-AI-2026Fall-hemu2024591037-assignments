"""E048 消融：关闭逐层截断着排序。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e046-without-killer-order"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_killer_order = False
