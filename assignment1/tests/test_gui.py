"""图形界面的无窗口配置检查。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from gui import load_puzzle_position, validate_canvas_size, validate_gui_config  # noqa: E402
from gomoku_game import BLACK, GomokuGame  # noqa: E402


class GuiConfigurationTests(unittest.TestCase):
    def test_accepts_assignment_range(self):
        validate_gui_config(5, 3, 0.05)
        validate_gui_config(15, 15, 5.0)

    def test_rejects_invalid_range_and_time(self):
        for arguments in ((4, 3, 1.0), (16, 5, 1.0), (9, 2, 1.0), (9, 10, 1.0), (9, 4, 0.0)):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    validate_gui_config(*arguments)

    def test_canvas_size_range(self):
        validate_canvas_size(600)
        validate_canvas_size(1_300)
        for canvas_size in (599, 1_301):
            with self.subTest(canvas_size=canvas_size):
                with self.assertRaises(ValueError):
                    validate_canvas_size(canvas_size)

    def test_load_puzzle_sets_blue_to_move(self):
        game = GomokuGame(15, 5)
        load_puzzle_position(game, 6)
        self.assertEqual(game.current_player, BLACK)
        self.assertEqual(game.board[2][7], 0)
        self.assertGreater(game.move_count, 0)
        self.assertFalse(game.is_finished)


if __name__ == "__main__":
    unittest.main(verbosity=2)
