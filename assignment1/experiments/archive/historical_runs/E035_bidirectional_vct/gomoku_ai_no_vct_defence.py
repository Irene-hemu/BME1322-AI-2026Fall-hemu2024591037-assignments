"""E035 消融：关闭对手 VCT 的根节点验证。"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from gomoku_ai import GomokuAI as OfficialAI

NAME = "vct-no-bidirectional-defence"


class GomokuAI(OfficialAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_opponent_vct_defense = False
