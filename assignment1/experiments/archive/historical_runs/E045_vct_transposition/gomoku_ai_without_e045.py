"""E045 消融：关闭 VCT 子树置换表。"""

from gomoku_ai import GomokuAI as _OfficialAI

NAME = "e044-without-vct-tt"


class GomokuAI(_OfficialAI):
    def _vct_status(self, board, attacker, deadline, remaining,
                    root_choice=None):
        return self._vct_status_uncached(
            board, attacker, deadline, remaining, root_choice)
