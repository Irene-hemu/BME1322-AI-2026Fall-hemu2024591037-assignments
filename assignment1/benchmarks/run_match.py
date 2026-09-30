"""命令行运行 A2 对局，并把完整记录写成 JSON。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from benchmarks.match_runner import play_match  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="运行广义五子棋协议 AI 对局并保存 JSON 记录")
    parser.add_argument("ai_a", help="AI 文件 A；偶数局执黑")
    parser.add_argument("ai_b", help="AI 文件 B；偶数局执白")
    parser.add_argument("--board", type=int, default=9)
    parser.add_argument("--win", type=int, default=4)
    parser.add_argument("--time", type=float, default=1.0)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = play_match(args.ai_a, args.ai_b, board_size=args.board, win_length=args.win, time_limit=args.time, games=args.games)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    for record in records:
        result = record["result"]
        print(f"Game {record['game_number']}: winner={result['winner']}, {result['reason']}, {result['moves']} moves")


if __name__ == "__main__":
    main()
