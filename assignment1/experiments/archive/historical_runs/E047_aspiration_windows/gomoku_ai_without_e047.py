"""E047 消融：迭代加深各层均使用全窗口。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e046-full-root-window"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_aspiration_windows = False
