"""Architecture group ablation: remove enhanced candidate generation and ordering."""
from gomoku_ai import GomokuAI as FinalAI

NAME = "group-ablation-basic-move-selection"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_remote_candidates = False
        self.use_compound_candidate_order = False
