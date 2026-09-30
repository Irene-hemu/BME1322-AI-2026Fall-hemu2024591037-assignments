"""A1：广义五子棋规则引擎测试。"""

from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from gomoku_game import (  # noqa: E402
    BLACK,
    EMPTY,
    WHITE,
    GameFinishedError,
    GomokuGame,
    InvalidMoveError,
    validate_configuration,
)


def load_official_check_win():
    """只加载教师随题目提供的裁判规则函数，作为随机局面对照。"""
    arena_path = REPO_DIR / "assignment-1-code" / "arena.py"
    spec = importlib.util.spec_from_file_location("official_arena_for_tests", arena_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载课程提供的 arena.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_win


OFFICIAL_CHECK_WIN = load_official_check_win()


class ConfigurationTests(unittest.TestCase):
    def test_rejects_invalid_configurations(self):
        for board_size, win_length in ((2, 3), (5, 2), (5, 6), (True, 3), (5, False)):
            with self.subTest(board_size=board_size, win_length=win_length):
                with self.assertRaises(ValueError):
                    validate_configuration(board_size, win_length)

    def test_every_assignment_configuration_can_create_game(self):
        for board_size in range(5, 16):
            for win_length in range(3, board_size + 1):
                with self.subTest(board_size=board_size, win_length=win_length):
                    game = GomokuGame(board_size, win_length)
                    self.assertEqual(len(game.board), board_size)
                    self.assertEqual(len(game.legal_moves()), board_size * board_size)


class RuleTests(unittest.TestCase):
    def _game_with_line(self, direction: tuple[int, int], length: int, board_size: int = 7) -> GomokuGame:
        game = GomokuGame(board_size, length)
        start_row = 0 if direction[0] >= 0 else length - 1
        start_col = 0 if direction[1] >= 0 else length - 1
        for step in range(length):
            row = start_row + direction[0] * step
            col = start_col + direction[1] * step
            game.board[row][col] = BLACK
        return game

    def test_all_four_directions_win(self):
        for direction in ((0, 1), (1, 0), (1, 1), (1, -1)):
            with self.subTest(direction=direction):
                game = self._game_with_line(direction, 5)
                row = 0 if direction[0] >= 0 else 4
                col = 0 if direction[1] >= 0 else 4
                self.assertTrue(game.check_win_from(row, col, BLACK))

    def test_longer_than_k_is_still_a_win(self):
        game = self._game_with_line((0, 1), 5)
        game.win_length = 4
        self.assertTrue(game.check_win_from(0, 2, BLACK))

    def test_gap_breaks_a_line(self):
        game = GomokuGame(7, 5)
        for col in (0, 1, 3, 4):
            game.board[2][col] = BLACK
        self.assertFalse(game.check_win_from(2, 1, BLACK))

    def test_illegal_move_does_not_change_board(self):
        game = GomokuGame(5, 3)
        before = game.board_copy()
        with self.assertRaises(InvalidMoveError):
            game.play_move(-1, 0)
        self.assertEqual(before, game.board)
        game.play_move(0, 0)
        before = game.board_copy()
        with self.assertRaises(InvalidMoveError):
            game.play_move(0, 0)
        self.assertEqual(before, game.board)

    def test_last_cell_winning_move_is_a_win_not_draw(self):
        game = GomokuGame(3, 3)
        # 落子前棋盘只剩 (2, 2)，黑棋在那里落子后主对角线获胜。
        game.board = [[BLACK, WHITE, WHITE], [WHITE, BLACK, BLACK], [WHITE, BLACK, EMPTY]]
        game.move_count = 8
        game.current_player = BLACK
        game.play_move(2, 2)
        self.assertEqual(game.winner, BLACK)
        self.assertFalse(game.is_draw)
        with self.assertRaises(GameFinishedError):
            game.play_move(0, 0)

    def test_winning_line_is_available_for_ui_highlight(self):
        game = GomokuGame(5, 3)
        for move in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
            game.play_move(*move)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.winning_line, [(0, 0), (0, 1), (0, 2)])

    def test_draw_and_no_moves_after_draw(self):
        game = GomokuGame(3, 3)
        # 终局为 X O X / X O O / O X X，没有任一方三连。
        for move in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 0), (1, 2), (2, 1), (2, 0), (2, 2)):
            game.play_move(*move)
        self.assertEqual(game.winner, EMPTY)
        self.assertTrue(game.is_draw)
        self.assertEqual(game.legal_moves(), [])


class OfficialAgreementTests(unittest.TestCase):
    def test_random_legal_games_agree_with_official_win_check(self):
        random_generator = random.Random(20260928)
        configurations = ((5, 3), (5, 5), (9, 4), (15, 5), (15, 7))
        for board_size, win_length in configurations:
            for game_index in range(12):
                with self.subTest(board_size=board_size, win_length=win_length, game_index=game_index):
                    game = GomokuGame(board_size, win_length)
                    while not game.is_finished:
                        row, col = random_generator.choice(game.legal_moves())
                        player = game.current_player
                        game.play_move(row, col)
                        self.assertEqual(
                            game.winner == player,
                            OFFICIAL_CHECK_WIN(game.board, row, col, player, win_length),
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
