"""用 OpenSpiel MNK 交叉验证本项目记录的棋谱和终局结果。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="用 OpenSpiel MNK 复核比赛棋谱")
    parser.add_argument("games", type=Path, help="run_suite 生成的 games.json")
    args = parser.parse_args()
    try:
        import pyspiel
    except ImportError as exc:
        raise SystemExit("缺少可选依赖 open_spiel；请先执行 python -m pip install open_spiel") from exc
    records = json.loads(args.games.read_text(encoding="utf-8"))
    checked = 0
    for record in records:
        config = record["config"]
        game = pyspiel.load_game("mnk", {"m": config["board_size"], "n": config["board_size"], "k": config["win_length"]})
        state = game.new_initial_state()
        for event in record["events"]:
            if "move" not in event:
                break
            row, col = event["move"]
            state.apply_action(row * config["board_size"] + col)
        expected = record["result"]["winner"]
        actual = 0 if not state.is_terminal() or state.returns() == [0.0, 0.0] else (1 if state.returns()[0] > 0 else 2)
        natural = record["result"]["reason"] in {f"{config['win_length']}-in-a-row", "board_full"}
        if natural and (not state.is_terminal() or actual != expected):
            raise AssertionError(f"{record['evaluation_game_id']}: OpenSpiel={actual}, 本项目={expected}")
        checked += 1
    print(f"OpenSpiel MNK 复核通过：{checked} 局")


if __name__ == "__main__":
    main()
