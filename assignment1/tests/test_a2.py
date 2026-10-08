"""A2：协议对局、记录重放与战术题测试。"""

from __future__ import annotations

import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402
from benchmarks.match_runner import play_match, replay_record  # noqa: E402


class MatchRecordTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pyspiel"), "未安装可选依赖 open_spiel")
    def test_open_spiel_mcts_adapter_returns_legal_move(self):
        ai_class, name = load_ai(PROJECT_DIR / "evaluation" / "external" / "open_spiel_mcts_ai.py")
        ai = ai_class(2, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        board[2][2] = 1
        move = ai.get_move(board, (2, 2), 1.0)
        self.assertEqual(name, "OpenSpiel MCTS（外部）")
        self.assertTrue(0 <= move[0] < 5 and 0 <= move[1] < 5)
        self.assertEqual(board[move[0]][move[1]], 0)

    def test_external_ai_can_import_sibling_module(self):
        with tempfile.TemporaryDirectory() as directory:
            external_dir = Path(directory)
            (external_dir / "helper.py").write_text("MOVE = (0, 0)\n", encoding="utf-8")
            (external_dir / "external_ai.py").write_text(
                "from helper import MOVE\n"
                "NAME = 'external-with-helper'\n"
                "class GomokuAI:\n"
                "    def __init__(self, player_id, board_size, win_length): pass\n"
                "    def get_move(self, board, last_opponent_move, time_limit): return MOVE\n",
                encoding="utf-8",
            )
            ai_class, name = load_ai(external_dir / "external_ai.py")
            self.assertEqual(name, "external-with-helper")
            self.assertEqual(ai_class(1, 5, 3).get_move([[0] * 5 for _ in range(5)], None, 1.0), (0, 0))

    def test_match_record_replays_to_same_result(self):
        records = play_match(
            PROJECT_DIR / "benchmarks" / "opponents" / "tactical_baseline.py",
            PROJECT_DIR / "random_ai.py",
            board_size=5,
            win_length=3,
            time_limit=1.0,
            games=2,
        )
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0]["players"]["black"], records[1]["players"]["black"])
        for record in records:
            replayed = replay_record(record)
            self.assertEqual(replayed.board, record["final_board"])
            self.assertEqual(replayed.move_count, record["result"]["moves"])
            self.assertIn(record["result"]["reason"], {"3-in-a-row", "board_full"})
            self.assertTrue(all("elapsed_seconds" in event for event in record["events"]))


class TacticTests(unittest.TestCase):
    def test_tactical_baseline_solves_first_development_set(self):
        cases_path = PROJECT_DIR / "tests" / "fixtures" / "tactics_dev.json"
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        ai_class, _ = load_ai(PROJECT_DIR / "benchmarks" / "opponents" / "tactical_baseline.py")
        for case in cases:
            if case.get("tier", "A2") != "A2":
                continue
            with self.subTest(case=case["id"]):
                ai = ai_class(case["player_to_move"], case["board_size"], case["win_length"])
                move = ai.get_move([row[:] for row in case["board"]], case["last_opponent_move"], 1.0)
                self.assertIn(list(move), case["acceptable_moves"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
