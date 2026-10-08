from gomoku_ai import GomokuAI as CurrentAI


class GomokuAI(CurrentAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_adaptive_time_reserve = False


NAME = "e053-fixed-90-percent-time"
