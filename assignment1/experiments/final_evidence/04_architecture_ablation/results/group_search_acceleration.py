"""Architecture group ablation: remove full-path local terminal scans."""
from gomoku_ai import GomokuAI as FinalAI

NAME = "group-ablation-no-search-acceleration"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_local_win_scan = False
