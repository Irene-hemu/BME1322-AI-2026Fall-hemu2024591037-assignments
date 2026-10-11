"""X2 威胁关系评价的局部正确性测试。"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


PATH = (Path(__file__).resolve().parents[1] / "experiments" /
        "refactor_candidates" / "X2_threat_relation_evaluation" / "gomoku_ai.py")


def candidate_class():
    spec = importlib.util.spec_from_file_location("x2_relation", PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.GomokuAI


class ThreatRelationTests(unittest.TestCase):
    def test_preparation_point_with_two_distinct_completions_gets_bonus(self):
        ai = candidate_class()(1, 4, 4)
        board = [[0] * 4 for _ in range(4)]
        # (2, 0) 连向 (2, 3) 与 (3, 0)：落在 (2, 0) 后留下两个不同胜点。
        for row, col in ((2, 1), (2, 2), (0, 0), (1, 0)):
            board[row][col] = 1
        ai.use_threat_relation_evaluation = False
        baseline = ai._evaluate(board)
        ai.use_threat_relation_evaluation = True
        self.assertEqual(ai._evaluate(board) - baseline, 6 * 10**3)

    def test_same_completion_is_counted_once(self):
        ai = candidate_class()(1, 4, 4)
        wins = {(1, 1)}
        adjacency = {(0, 0): {(1, 1)}}
        self.assertEqual(ai._threat_relation_utility(wins, adjacency), 0)


if __name__ == "__main__":
    unittest.main()
