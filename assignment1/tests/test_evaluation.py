"""冻结评测开局与配对赛记录的基本一致性检查。"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from benchmarks.match_runner import play_one_game, replay_record  # noqa: E402
from benchmarks.opponents.tactical_baseline import GomokuAI  # noqa: E402
from evaluation.isolated_match import play_one_game_isolated  # noqa: E402
from evaluation.run_suite import _openings_for, _sample_configurations  # noqa: E402
from evaluation.run_iterations import (  # noqa: E402
    decision_labels,
    has_one_move_double_threat,
    immediate_wins,
    quiet_openings,
)
from gomoku_game import GomokuGame  # noqa: E402


class EvaluationFixtureTests(unittest.TestCase):
    def test_iteration_tournament_suite_has_stratified_development_and_holdout_configs(self):
        suite = json.loads((PROJECT_DIR / "evaluation" / "configs" / "iteration_tournament_v1.json").read_text(encoding="utf-8"))
        development = [tuple(map(int, item.split("x"))) for item in suite["development_configs"]]
        generalization = [tuple(map(int, item.split("x"))) for item in suite["generalization_configs"]]
        self.assertEqual(len(development), 12)
        self.assertEqual(len(set(development)), 12)
        self.assertFalse(set(development) & set(generalization))
        self.assertTrue(all(5 <= n <= 15 and 3 <= k <= n for n, k in development + generalization))
        self.assertEqual(suite["time_limit_seconds"], 5.0)
        self.assertEqual(suite["standard_match_count"], 96)

    def test_decision_labels_classify_paths_without_inferring_quality(self):
        self.assertIn("vct_defense", decision_labels("切断对手 VCT", 0, 5.0))
        self.assertIn("regular_search", decision_labels("迭代加深 Alpha-Beta", 4, 5.0))
        fallback = decision_labels("预处理达到时限，返回合法候选", 0, 5.0)
        self.assertIn("fallback_timeout", fallback)
        self.assertIn("budget_exhausted", fallback)

    def test_all_formal_opening_books_have_twelve_legal_openings(self):
        root = PROJECT_DIR / "evaluation" / "openings"
        for path in sorted(root.glob("openings_*.json")):
            openings = json.loads(path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(openings), 12, path.name)
            self.assertEqual(len({item["id"] for item in openings}), len(openings), path.name)
            for opening in openings:
                self.assertEqual(len(opening["moves"]), len({tuple(move) for move in opening["moves"]}), opening["id"])

    def test_opening_is_preserved_and_replayable(self):
        opening = [(2, 2), (1, 1)]
        record = play_one_game(
            GomokuAI, GomokuAI, board_size=5, win_length=3, time_limit=0.5,
            black_id="candidate", white_id="baseline", opening_moves=opening,
        )
        self.assertEqual([event["move"] for event in record["events"][:2]], [[2, 2], [1, 1]])
        self.assertTrue(all(event.get("opening") for event in record["events"][:2]))
        replay_record(record)

    def test_isolated_runner_forfeits_and_reclaims_hanging_ai(self):
        root = PROJECT_DIR / "tests" / "fixtures"
        start = time.perf_counter()
        record = play_one_game_isolated(
            root / "hanging_ai.py", PROJECT_DIR / "benchmarks" / "opponents" / "tactical_baseline.py",
            board_size=5, win_length=3, time_limit=0.05, black_id="hanging", white_id="baseline",
        )
        self.assertEqual(record["result"]["winner"], 2)
        self.assertEqual(record["result"]["reason"], "timeout")
        self.assertLess(time.perf_counter() - start, 2.0)

    def test_stratified_six_rule_sampling_is_reproducible_and_in_range(self):
        suite = json.loads((PROJECT_DIR / "evaluation" / "configs" / "suite_v2.json").read_text(encoding="utf-8"))
        first, second = _sample_configurations(suite), _sample_configurations(suite)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(len({(item["board_size"], item["win_length"]) for item in first}), 6)
        self.assertTrue(all(5 <= item["board_size"] <= 15 and 3 <= item["win_length"] <= item["board_size"] for item in first))
        self.assertEqual({item["stratum"] for item in first}, {"minimum-k", "maximum-k", "small-board", "medium-board", "large-board", "general"})
        self.assertEqual(len(_openings_for(first[0], 12, suite["rule_sampling"]["seed"])), 12)

    def test_quiet_openings_exclude_immediate_and_one_move_double_threats(self):
        openings = quiet_openings(7, 3, 8, 20261004)
        self.assertTrue(all(not opening["moves"] for opening in openings))
        for opening in openings:
            game = GomokuGame(7, 3)
            for move in opening["moves"]:
                game.play_move(*move)
            self.assertFalse(immediate_wins(game, 1), opening["id"])
            self.assertFalse(immediate_wins(game, 2), opening["id"])
            self.assertFalse(
                has_one_move_double_threat(game, game.current_player),
                opening["id"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
