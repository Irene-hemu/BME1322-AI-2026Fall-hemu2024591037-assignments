"""A2：协议对局、记录重放与战术题测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402
from benchmarks.match_runner import play_match, replay_record  # noqa: E402


class MatchRecordTests(unittest.TestCase):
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
