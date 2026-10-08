"""E055 single-variable tactical phase-cap ablation."""
from gomoku_ai import GomokuAI as FinalAI
NAME = "ablation-uncapped-tactical-only"
class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.tactical_cap_seconds = float("inf")
