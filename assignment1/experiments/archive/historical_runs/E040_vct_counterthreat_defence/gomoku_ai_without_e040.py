"""E040 消融：VCT 防守仅占据威胁依赖点，不生成反先着。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "vct-without-counterthreat-defence"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_vct_three_state = False
