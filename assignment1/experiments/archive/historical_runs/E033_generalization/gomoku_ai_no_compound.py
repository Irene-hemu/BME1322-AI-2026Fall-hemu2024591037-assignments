"""E033 消融对照：关闭复合窗口评价，其余逻辑与正式版本一致。"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from gomoku_ai import GomokuAI as OfficialAI

NAME = "vct-no-compound-eval"


class GomokuAI(OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_compound_evaluation = False
