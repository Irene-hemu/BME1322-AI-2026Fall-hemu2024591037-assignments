"""E055 single-variable opponent-VCT-defense phase-cap ablation."""
from gomoku_ai import GomokuAI as FinalAI
NAME = "ablation-uncapped-opponent-vct-defense-only"
class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.vct_defense_cap_seconds = float("inf")
