"""Architecture group ablation: remove compound-window evaluation."""
from gomoku_ai import GomokuAI as FinalAI

NAME = "group-ablation-basic-evaluation"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_compound_evaluation = False
