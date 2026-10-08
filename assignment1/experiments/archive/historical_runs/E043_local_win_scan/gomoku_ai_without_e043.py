"""E043 消融：一步胜点扫描仍遍历棋盘全部空位。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "three-state-vct-with-global-win-scan"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_local_win_scan = False
