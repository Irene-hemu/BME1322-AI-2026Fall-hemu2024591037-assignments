"""E055 single-variable own-VCT phase-cap ablation."""
from gomoku_ai import GomokuAI as FinalAI
NAME = "ablation-uncapped-own-vct-only"
class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.vct_attack_cap_seconds = float("inf")
