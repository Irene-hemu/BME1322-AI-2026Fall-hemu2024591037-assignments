"""A4：CLI 三种模式和人类输入处理测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402
from gomoku_game import BLACK  # noqa: E402
from main_cli import (  # noqa: E402
    format_board,
    parse_human_move,
    play_ai_vs_ai,
    play_human_vs_ai,
    play_human_vs_human,
    validate_cli_config,
)


class CliHelperTests(unittest.TestCase):
    def test_parse_human_move_accepts_spaces_and_comma(self):
        self.assertEqual(parse_human_move("3 7"), (3, 7))
        self.assertEqual(parse_human_move("3,7"), (3, 7))
        with self.assertRaises(ValueError):
            parse_human_move("3")
        with self.assertRaises(ValueError):
            parse_human_move("x 7")

    def test_cli_configuration_matches_assignment_range(self):
        validate_cli_config(5, 3, 0.1)
        validate_cli_config(15, 15, 5.0)
        for args in ((4, 3, 1.0), (16, 5, 1.0), (5, 2, 1.0), (5, 3, 0.0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    validate_cli_config(*args)

    def test_board_display_contains_coordinates_and_stones(self):
        output = format_board([[1, 0], [0, 2]])
        self.assertIn("0", output)
        self.assertIn("1", output)
        self.assertIn("X", output)
        self.assertIn("O", output)


class ModeTests(unittest.TestCase):
    def test_human_vs_human_retries_invalid_input_and_finishes(self):
        answers = iter(["wrong", "0 0", "1 0", "0 1", "1 1", "0 2"])
        output = []
        game = play_human_vs_human(5, 3, input_fn=lambda _prompt: next(answers), output_fn=output.append, quiet=True)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.move_count, 5)
        self.assertTrue(any("输入无效" in line for line in output))

    def test_ai_vs_ai_finishes_under_assignment_configuration(self):
        black_class, black_name = load_ai(PROJECT_DIR / "gomoku_ai.py")
        white_class, white_name = load_ai(PROJECT_DIR / "random_ai.py")
        output = []
        game = play_ai_vs_ai(5, 3, black_class, black_name, white_class, white_name, 1.0, output_fn=output.append, quiet=True)
        self.assertTrue(game.is_finished)
        self.assertGreater(game.move_count, 0)
        self.assertTrue(any("游戏结束" in line for line in output))

    def test_human_vs_ai_uses_ai_first_move_then_allows_quit(self):
        ai_class, ai_name = load_ai(PROJECT_DIR / "gomoku_ai.py")
        output = []
        game = play_human_vs_ai(
            5,
            3,
            ai_class,
            ai_name,
            human_player=2,
            time_limit=1.0,
            input_fn=lambda _prompt: "q",
            output_fn=output.append,
            quiet=True,
        )
        self.assertEqual(game.move_count, 1)
        self.assertTrue(any("已退出" in line for line in output))


if __name__ == "__main__":
    unittest.main(verbosity=2)
