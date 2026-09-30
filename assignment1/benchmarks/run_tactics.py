"""运行指定 AI 在 A2 战术题上的表现。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 A2 战术题")
    parser.add_argument("ai_file")
    parser.add_argument("--fixtures", type=Path, default=PROJECT_DIR / "tests" / "fixtures" / "tactics_dev.json")
    parser.add_argument("--tier", help="只运行指定阶段的题目，例如 A2 或 B1")
    args = parser.parse_args()
    cases = json.loads(args.fixtures.read_text(encoding="utf-8"))
    if args.tier:
        cases = [case for case in cases if case.get("tier", "A2") == args.tier]
    if not cases:
        raise ValueError("没有匹配的战术题")
    ai_class, name = load_ai(args.ai_file)
    passed = 0
    for case in cases:
        ai = ai_class(case["player_to_move"], case["board_size"], case["win_length"])
        move = ai.get_move([row[:] for row in case["board"]], case["last_opponent_move"], 1.0)
        ok = list(move) in case["acceptable_moves"]
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {case['id']}: {move}; {case['purpose']}")
    print(f"{name}: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
