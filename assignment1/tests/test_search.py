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

    def test_prevents_double_threat_when_a_defense_exists(self):
        # 来自 GUI 实战复盘：白棋在 (1,5)/(5,1) 两端之一落子后会产生双胜点。
        board = [[0] * 9 for _ in range(9)]
        moves = (
            (4, 4, 1), (3, 3, 2), (3, 4, 1), (2, 4, 2),
            (5, 4, 1), (6, 4, 2), (5, 3, 1), (3, 5, 2),
            (5, 5, 1), (5, 2, 2), (5, 6, 1), (5, 7, 2),
            (4, 6, 1), (4, 2, 2),
        )
        for row, col, player in moves:
            board[row][col] = player
        ai = AI_CLASS(1, 9, 5)
        original = copy.deepcopy(board)
        self.assertIn(ai.get_move(board, (4, 2), 1.0), ((1, 5), (5, 1)))
        self.assertEqual(ai.decision_reason, "防止对手双威胁")
        self.assertEqual(board, original)

    def test_unavoidable_double_threat_is_labeled_without_stale_search_data(self):
        board = [[0] * 9 for _ in range(9)]
        moves = (
            (4, 4, 1), (3, 3, 2), (3, 4, 1), (2, 4, 2),
            (5, 4, 1), (6, 4, 2), (5, 3, 1), (3, 5, 2),
            (5, 5, 1), (5, 2, 2), (5, 6, 1), (5, 7, 2),
            (4, 6, 1), (4, 2, 2), (4, 5, 1), (5, 1, 2),
        )
        for row, col, player in moves:
            board[row][col] = player
        ai = AI_CLASS(1, 9, 5)
        self.assertIn(ai.get_move(board, (5, 1), 1.0), ((1, 5), (6, 0)))
        self.assertEqual(ai.decision_reason, "对手双威胁已形成，只能封堵一端")
        self.assertEqual(ai.last_completed_depth, 0)
        self.assertEqual(ai.nodes_searched, 0)

    def test_15x15_tactical_scan_catches_low_ranked_diagonal_fork(self):
        # GUI 实战复盘：白棋 (6,7)-(7,6)-(8,5) 的两端分别是
        # (5,8)/(9,4)。旧版 15×15 战术候选只扫前 16 个，两个端点
        # 排名第 18、24，黑棋因而未能防守。
        board = [[0] * 15 for _ in range(15)]
        moves = (
            (7, 7, 1), (6, 7, 2), (6, 6, 1), (8, 8, 2),
            (5, 5, 1), (7, 6, 2), (4, 5, 1), (4, 4, 2),
            (6, 5, 1), (7, 5, 2), (3, 5, 1), (2, 5, 2),
            (6, 4, 1), (8, 5, 2),
        )
        for row, col, player in moves:
            board[row][col] = player
        ai = AI_CLASS(1, 15, 5)
        original = copy.deepcopy(board)
        self.assertIn(ai.get_move(board, (8, 5), 1.0), ((5, 8), (9, 4)))
        self.assertEqual(ai.decision_reason, "防止对手双威胁")
        self.assertEqual(board, original)

    def test_vcf_extension_keeps_common_defense_in_gui_replay(self):
        # 15×15 GUI 实战复盘至第 52 手。白棋的 (3,9)/(7,13) 两条
        # 威胁共用 (7,13) 防守点；走 (3,9) 会把局面带入连续强制链。
        moves = (
            (7, 7), (6, 6), (5, 7), (5, 6), (4, 6), (6, 8), (6, 7), (4, 7),
            (7, 6), (5, 8), (8, 7), (9, 7), (7, 8), (7, 5), (7, 9), (7, 10),
            (6, 9), (5, 10), (8, 9), (9, 9), (8, 6), (8, 5), (9, 10), (10, 11),
            (9, 6), (10, 5), (6, 5), (5, 4), (10, 6), (11, 6), (9, 5), (8, 4),
            (10, 4), (11, 3), (9, 8), (10, 9), (8, 8), (8, 10), (10, 8), (11, 8),
            (9, 4), (9, 3), (10, 2), (4, 9), (6, 10), (5, 11), (6, 11),
            (6, 12), (5, 9), (7, 11), (5, 13), (4, 10),
        )
        board = [[0] * 15 for _ in range(15)]
        for index, (row, col) in enumerate(moves):
            board[row][col] = 1 if index % 2 == 0 else 2
        original = copy.deepcopy(board)
        ai = AI_CLASS(1, 15, 5)
        self.assertEqual(ai.get_move(board, moves[-1], 1.0), (7, 13))
        self.assertEqual(board, original)

    def test_residual_two_graph_matches_trial_fork_detection(self):
        import random

        rng = random.Random(20261008)
        for size, win_length in ((5, 3), (7, 4), (9, 5), (7, 7)):
            for _ in range(12):
                board = [[rng.choices((0, 1, 2), (7, 2, 2))[0]
                          for _ in range(size)] for _ in range(size)]
                ai = AI_CLASS(1, size, win_length)
                moves = ai._all_empty_moves(board)
                for player in (1, 2):
                    ai.use_window_graph_forks = False
                    by_trial = ai._fork_creators(board, player, moves, None)
                    ai.use_window_graph_forks = True
                    by_graph = ai._fork_creators(board, player, moves, None)
                    self.assertEqual(by_graph, by_trial)

    def test_graph_defense_coverage_counts_shared_block(self):
        graph = {
            (2, 2): {(2, 1), (2, 3), (1, 2)},
            (2, 1): {(2, 2), (1, 1)},
            (2, 3): {(2, 2)},
            (1, 2): {(2, 2), (0, 2)},
            (1, 1): {(2, 1)},
            (0, 2): {(1, 2)},
        }
        self.assertEqual(AI_CLASS._fork_defense_coverage(graph, (2, 2)), 3)
        self.assertEqual(AI_CLASS._fork_defense_coverage(graph, (2, 3)), 0)

    def test_raw_and_symmetric_tt_give_same_fixed_depth_value(self):
        board = [[0] * 7 for _ in range(7)]
        for row, col, player in ((3, 3, 1), (2, 3, 2), (3, 2, 1), (4, 4, 2)):
            board[row][col] = player
        values = []
        for symmetric in (False, True):
            ai = AI_CLASS(1, 7, 4)
            ai.use_symmetric_tt = symmetric
            ai._transposition_table = {}
            values.append(ai._alphabeta_value(
                board, 2, 1, (4, 4), 2,
                -(10 ** 18), 10 ** 18,
                candidate_limit=8))
        self.assertEqual(values[0], values[1])

    def test_window_graph_details_match_trial_generation(self):
        import random

        rng = random.Random(2054)
        for size, win_length in ((5, 3), (7, 4), (9, 5), (7, 7)):
            for _ in range(10):
                board = [[rng.choices((0, 1, 2), (7, 2, 2))[0]
                          for _ in range(size)] for _ in range(size)]
                ai = AI_CLASS(1, size, win_length)
                moves = ai._all_empty_moves(board)
                for player in (1, 2):
                    ai.use_window_graph_details = False
                    trial = ai._fork_details(board, player, moves, None)
                    ai.use_window_graph_details = True
                    graph = ai._fork_details(board, player, moves, None)
                    normalized_trial = {
                        (move, frozenset(wins)) for move, wins in trial
                    }
                    normalized_graph = {
                        (move, frozenset(wins)) for move, wins in graph
                    }
                    self.assertEqual(normalized_graph, normalized_trial)


class ProtocolTests(unittest.TestCase):
    def test_adaptive_time_reserve_scales_without_consuming_full_limit(self):
        ai = AI_CLASS(1, 15, 5)
        self.assertAlmostEqual(ai._usable_time(0.001), 0.0008)
        self.assertAlmostEqual(ai._usable_time(1.0), 0.97)
        self.assertAlmostEqual(ai._usable_time(5.0), 4.95)
        for limit in (0.001, 0.1, 1.0, 5.0):
            self.assertGreaterEqual(ai._usable_time(limit), 0)
            self.assertLess(ai._usable_time(limit), limit)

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
