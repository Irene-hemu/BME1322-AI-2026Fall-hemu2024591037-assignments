"""E039 消融：静态评价忽略下一手行棋方。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "remote-intersections-without-tempo-eval"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_tempo_evaluation = False
