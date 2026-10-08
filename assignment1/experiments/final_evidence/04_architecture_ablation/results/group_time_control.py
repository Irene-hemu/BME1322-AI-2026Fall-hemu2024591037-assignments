"""Architecture group ablation: remove five-second adaptive reserve and phase caps."""
from gomoku_ai import GomokuAI as FinalAI

NAME = "group-ablation-basic-time-control"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_adaptive_time_reserve = False
        self.tactical_cap_seconds = float("inf")
        self.vct_attack_cap_seconds = float("inf")
        self.vct_defense_cap_seconds = float("inf")
