"""E041 消融：将 VCT 深度边界按旧实现视为完整否证。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "vct-with-binary-proof-state"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_vct_three_state = False
