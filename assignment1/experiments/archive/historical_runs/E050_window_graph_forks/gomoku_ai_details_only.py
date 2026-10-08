"""E050 single-variable window-detail ablation."""
from gomoku_ai import GomokuAI as FinalAI
NAME = "ablation-window-graph-details-only"
class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_window_graph_forks = True
        self.use_window_graph_details = False
