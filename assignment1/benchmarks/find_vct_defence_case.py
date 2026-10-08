"""寻找双向 VCT 防守相对直接双威胁检查有独立作用的合法中盘。"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI, SearchTimeout


def main():
    rng = random.Random(20261007)
    for attempt in range(1200):
        n, k = 9, 4
        board = [[0] * n for _ in range(n)]
        cells = [(r, c) for r in range(n) for c in range(n)]
        rng.shuffle(cells)
        stones = rng.randrange(8, 19)
        for ply, (r, c) in enumerate(cells[:stones]):
            board[r][c] = 1 if ply % 2 == 0 else 2
        player = 1 if stones % 2 == 0 else 2
        opponent = 3 - player
        ai = GomokuAI(player, n, k)
        # 排除已经结束或已有直接双威胁的局面。
        if any(ai._is_win_from(board, r, c, board[r][c])
               for r in range(n) for c in range(n) if board[r][c]):
            continue
        try:
            if ai._fork_creators(
                    board, opponent,
                    ai._ordered_candidates(board, opponent, 32),
                    time.perf_counter() + 0.02):
                continue
            if not ai._vct_forced_win(
                    board, opponent, time.perf_counter() + 0.04, 3, []):
                continue
        except SearchTimeout:
            continue
        safe = []
        for move in ai._ordered_candidates(board, player, 16):
            board[move[0]][move[1]] = player
            try:
                try:
                    loses = ai._vct_forced_win(
                        board, opponent, time.perf_counter() + 0.04, 3, [])
                except SearchTimeout:
                    loses = True
                if not loses:
                    safe.append(move)
            finally:
                board[move[0]][move[1]] = 0
        if safe:
            baseline = GomokuAI(player, n, k)
            baseline.use_opponent_vct_defense = False
            baseline_move = baseline.get_move(board, None, 1.0)
            if baseline_move in safe:
                continue
            output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E035_bidirectional_vct/case.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = {"attempt": attempt, "board": board,
                       "player": player, "safe": safe,
                       "baseline_move": baseline_move}
            output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps(payload))
            return
    raise SystemExit("no independent case found")


if __name__ == "__main__":
    main()
