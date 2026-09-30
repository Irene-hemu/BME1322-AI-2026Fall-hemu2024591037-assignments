# -*- coding: utf-8 -*-
"""课程提供的随机合法落子参考 AI。

来源：Assignment 1 附带的 random_ai.py；内容保持等价，用于本项目自测。
"""

import random

NAME = "course-random"


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def get_move(self, board, last_opponent_move, time_limit):
        empties = [
            (row, col)
            for row in range(self.board_size)
            for col in range(self.board_size)
            if board[row][col] == 0
        ]
        return random.choice(empties)
