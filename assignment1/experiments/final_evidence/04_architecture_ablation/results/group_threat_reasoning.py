"""Architecture group ablation: remove advanced threat-space reasoning."""
from gomoku_ai import GomokuAI as FinalAI

NAME = "group-ablation-no-threat-reasoning"


class GomokuAI(FinalAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_opponent_vct_defense = False
        self.use_compound_vct_risk = False
        self.use_vct_attack_order = False
        self.use_vct_three_state = False
        self.use_vct_transposition = False
        self.use_window_graph_forks = False
        self.use_window_graph_details = False
