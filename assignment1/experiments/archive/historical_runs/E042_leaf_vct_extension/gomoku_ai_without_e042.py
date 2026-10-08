"""E042 消融：叶节点仅延伸直接应手、双威胁与 VCF。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "three-state-vct-without-leaf-vct"


class GomokuAI(_OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_leaf_vct = False
