"""A3：MiniMax、Alpha-Beta 与协议 AI 的测试。"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402


AI_CLASS, _ = load_ai(PROJECT_DIR / "gomoku_ai.py")
WIN_SCORE = 10**18


class SearchCorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.ai = AI_CLASS(1, 5, 3)
        # 合法可达局面：黑、白各两子，轮到黑棋。
        self.board = [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 2, 1, 0, 0],
            [0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0],
        ]

    def test_minimax_and_alpha_beta_return_same_value_on_same_tree(self):
        original = copy.deepcopy(self.board)
        self.ai.nodes_searched = 0
        minimax_value = self.ai._minimax_value(self.board, 2, 1, (3, 3), 2, candidate_limit=None)
        minimax_nodes = self.ai.nodes_searched
        self.assertEqual(self.board, original)

        self.ai.nodes_searched = 0
        alpha_beta_value = self.ai._alphabeta_value(
            self.board, 2, 1, (3, 3), 2, -WIN_SCORE, WIN_SCORE, candidate_limit=None
        )
        alpha_beta_nodes = self.ai.nodes_searched
        self.assertEqual(self.board, original)
        self.assertEqual(minimax_value, alpha_beta_value)
        self.assertLessEqual(alpha_beta_nodes, minimax_nodes)

    def test_immediate_win_has_priority(self):
        board = [
            [1, 1, 0, 0, 0],
            [2, 2, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        original = copy.deepcopy(board)
        self.assertEqual(self.ai.get_move(board, (1, 1), 0.5), (0, 2))
        self.assertEqual(board, original)

    def test_immediate_opponent_win_is_blocked(self):
        board = [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [2, 2, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
        ]
        original = copy.deepcopy(board)
        self.assertEqual(self.ai.get_move(board, (2, 1), 0.5), (2, 2))
        self.assertEqual(board, original)


class ProtocolTests(unittest.TestCase):
    def test_empty_board_returns_legal_native_int_tuple(self):
        ai = AI_CLASS(1, 9, 4)
        board = [[0] * 9 for _ in range(9)]
        move = ai.get_move(board, None, 0.1)
        self.assertIsInstance(move, tuple)
        self.assertEqual(move, (4, 4))
        self.assertTrue(all(type(value) is int for value in move))
        self.assertEqual(board, [[0] * 9 for _ in range(9)])

    def test_short_time_still_returns_legal_move(self):
        ai = AI_CLASS(2, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        board[7][7] = 1
        original = copy.deepcopy(board)
        move = ai.get_move(board, (7, 7), 0.001)
        self.assertEqual(type(move), tuple)
        self.assertTrue(0 <= move[0] < 15 and 0 <= move[1] < 15)
        self.assertEqual(board[move[0]][move[1]], 0)
        self.assertEqual(board, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
