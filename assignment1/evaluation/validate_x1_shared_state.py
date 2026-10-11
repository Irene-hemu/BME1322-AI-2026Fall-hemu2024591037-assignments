"""X1-S 的增量威胁状态等值验证。

把候选状态暂时摘除后调用同一份原始全扫描实现，因此比较的是结果，
而不是两个相同缓存可能共同携带的错误。
"""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "experiments" / "refactor_candidates" / "X1_shared_threat_state" / "gomoku_ai.py"


def load_candidate():
    spec = importlib.util.spec_from_file_location("x1_shared_state", CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main():
    module = load_candidate()
    rng = random.Random(20261009)
    checks = 0
    for size, length in ((5, 3), (7, 4), (9, 5), (15, 5)):
        for _trial in range(25):
            board = [[0] * size for _ in range(size)]
            cells = [(row, col) for row in range(size) for col in range(size)]
            rng.shuffle(cells)
            for row, col in cells[:min(20, size * size // 3)]:
                board[row][col] = rng.choice((1, 2))
            ai = module.GomokuAI(1, size, length)
            tracked = ai._make_tracked_board(board)
            for _step in range(12):
                state = ai._threat_state
                ai._threat_state = None
                scanned_score = ai._evaluate(tracked)
                scanned_graph = ai._residual_two_graph(tracked, 1)
                ai._threat_state = state
                assert ai._evaluate(tracked) == scanned_score
                assert ai._residual_two_graph(tracked, 1) == scanned_graph
                checks += 2
                empty = [(row, col) for row in range(size) for col in range(size)
                         if tracked[row][col] == 0]
                if not empty:
                    break
                row, col = rng.choice(empty)
                tracked[row][col] = rng.choice((1, 2))
    print(f"X1 shared-state equivalence passed: {checks} comparisons")


if __name__ == "__main__":
    main()
