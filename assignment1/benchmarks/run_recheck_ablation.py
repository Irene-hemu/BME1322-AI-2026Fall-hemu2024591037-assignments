"""从再次对弈的第 7 手后继续，以同一对手比较复合窗口评价。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.recheck_games import GAMES
from gomoku_ai import GomokuAI


PREFIX = GAMES["recheck_1_ai_white_black_win_27"][:7]


def play(use_compound):
    board = [[0] * 15 for _ in range(15)]
    for ply, move in enumerate(PREFIX, 1):
        board[move[0]][move[1]] = 1 if ply % 2 else 2
    black = GomokuAI(1, 15, 5)
    white = GomokuAI(2, 15, 5)
    white.use_compound_evaluation = use_compound
    moves = list(PREFIX)
    times = []
    winner = 0
    while len(moves) < 225:
        player = 1 if len(moves) % 2 == 0 else 2
        ai = black if player == 1 else white
        started = time.perf_counter()
        move = ai.get_move(board, moves[-1], 1.0)
        times.append(time.perf_counter() - started)
        if board[move[0]][move[1]]:
            raise AssertionError((player, move))
        board[move[0]][move[1]] = player
        moves.append(move)
        if ai._is_win_from(board, move[0], move[1], player):
            winner = player
            break
    return {"compound": use_compound, "winner": winner,
            "plies": len(moves), "moves": moves,
            "max_seconds": max(times, default=0)}


def main():
    results = []
    for enabled in (False, True):
        for repeat in range(3):
            item = play(enabled)
            item["repeat"] = repeat + 1
            results.append(item)
            print(enabled, repeat + 1, item["winner"], item["plies"],
                  round(item["max_seconds"], 6), flush=True)
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E032_compound_eval"
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
