"""候选进入配对赛前的规则、协议和小型战术回归检查。"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from ai_loader import load_ai

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = PROJECT_DIR / "tests" / "fixtures" / "tactics_dev.json"


def run_preflight(ai_path: Path, time_limit: float, fixtures: Path = DEFAULT_FIXTURES) -> dict[str, Any]:
    """检查输入不变、返回合法、时限与开发回归题，不把它当作综合棋力评分。"""
    ai_class, name = load_ai(ai_path)
    cases = json.loads(fixtures.read_text(encoding="utf-8"))
    samples = []
    for case in cases:
        board = copy.deepcopy(case["board"])
        original = copy.deepcopy(board)
        ai = ai_class(case["player_to_move"], case["board_size"], case["win_length"])
        start = time.perf_counter()
        try:
            move = ai.get_move(board, tuple(case["last_opponent_move"]) if case["last_opponent_move"] else None, time_limit)
            error = None
        except BaseException as exc:
            move, error = None, repr(exc)
        seconds = time.perf_counter() - start
        legal = isinstance(move, tuple) and len(move) == 2 and all(type(value) is int for value in move) and 0 <= move[0] < case["board_size"] and 0 <= move[1] < case["board_size"] and original[move[0]][move[1]] == 0
        passed = error is None and seconds <= time_limit and board == original and legal and list(move) in case["acceptable_moves"]
        samples.append({"id": case["id"], "passed": passed, "move": list(move) if isinstance(move, tuple) else move, "seconds": seconds, "error": error, "input_unchanged": board == original, "legal": legal})
    return {"ai": name, "fixtures": str(fixtures), "passed": all(sample["passed"] for sample in samples), "cases_passed": sum(sample["passed"] for sample in samples), "cases_total": len(samples), "samples": samples}
