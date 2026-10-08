"""E034 候选：对手复合窗口采用 1.1 倍权重。"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from gomoku_ai import GomokuAI as OfficialAI

NAME = "vct-compound-defence-1.1"


class GomokuAI(OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.compound_defense_numerator = 11
        self.compound_defense_denominator = 10
