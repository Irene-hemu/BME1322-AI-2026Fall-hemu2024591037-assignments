"""E049 消融：内部各层保持固定候选宽度。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e046-fixed-width"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_progressive_width = False
