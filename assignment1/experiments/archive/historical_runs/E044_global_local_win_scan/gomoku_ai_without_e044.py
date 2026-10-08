"""E044 消融：威胁证明器中的一步胜点恢复为全盘扫描。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e043-leaf-local-win-scan"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_local_win_scan = False
