"""E038 消融：关闭根节点远距多方向交汇候选。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "compound-vct-before-remote-intersections"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_remote_candidates = False
