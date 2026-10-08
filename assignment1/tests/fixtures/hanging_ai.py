"""仅供评测隔离测试：模拟永不按时返回的第三方 AI。"""

import time

NAME = "hanging-test-ai"


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        pass

    def get_move(self, board, last_opponent_move, time_limit):
        time.sleep(10)
        return (0, 0)
