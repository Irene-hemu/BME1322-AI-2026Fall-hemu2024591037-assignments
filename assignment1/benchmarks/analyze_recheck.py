"""复核再次测试的棋局，并比较 VCT 消融前后的决策。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.medium_opponent_games import GAMES as MEDIUM_GAMES
from benchmarks.recheck_games import AI_COLOR, GAMES
from gomoku_ai import GomokuAI, SearchTimeout


def board_after(moves, plies):
    board = [[0] * 15 for _ in range(15)]
    for ply, move in enumerate(moves[:plies], 1):
        if board[move[0]][move[1]]:
            raise AssertionError((ply, move))
        board[move[0]][move[1]] = 1 if ply % 2 else 2
    return board


def first_win(moves):
    board = [[0] * 15 for _ in range(15)]
    probe = GomokuAI(1, 15, 5)
    for ply, move in enumerate(moves, 1):
        player = 1 if ply % 2 else 2
        board[move[0]][move[1]] = player
        if probe._is_win_from(board, move[0], move[1], player):
            return ply, player
    return None


def vct_status(board, attacker, budget=0.15):
    probe = GomokuAI(attacker, 15, 5)
    choice = []
    started = time.perf_counter()
    try:
        value = probe._vct_forced_win(
            board, attacker, started + budget, probe.vct_limit, choice)
        timed_out = False
    except SearchTimeout:
        value, timed_out = None, True
    return {"proved": value, "root": choice[0] if choice else None,
            "timed_out": timed_out,
            "seconds": round(time.perf_counter() - started, 6)}


def decision(board, player, use_vct):
    ai = GomokuAI(player, 15, 5)
    if not use_vct:
        ai.vct_limit = 0
    started = time.perf_counter()
    move = ai.get_move(board, None, 1.0)
    return {"move": move, "reason": ai.decision_reason,
            "depth": ai.last_completed_depth, "nodes": ai.nodes_searched,
            "seconds": round(time.perf_counter() - started, 6)}


def analyze(name, moves):
    ai_color = AI_COLOR[name]
    records = []
    first_opponent_vct = None
    for before in range(len(moves)):
        to_move = 1 if before % 2 == 0 else 2
        board = board_after(moves, before)
        opponent = 3 - ai_color
        status = vct_status(board, opponent)
        if status["proved"] and first_opponent_vct is None:
            first_opponent_vct = {"after_ply": before, **status}
        if to_move != ai_color:
            continue
        enabled = decision(board, ai_color, True)
        disabled = decision(board, ai_color, False)
        records.append({
            "ply": before + 1,
            "recorded": moves[before],
            "with_vct": enabled,
            "without_vct": disabled,
            "opponent_vct_before_move": status,
        })
    return {"name": name, "plies": len(moves), "ai_color": ai_color,
            "first_win": first_win(moves),
            "first_opponent_vct": first_opponent_vct,
            "decisions": records}


def main():
    result = [analyze(name, moves) for name, moves in GAMES.items()]
    duplicate = (GAMES["recheck_2_ai_black_prefix_39"] ==
                 MEDIUM_GAMES["medium_4_white_win_40"][:39])
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E031_recheck"
    output.mkdir(parents=True, exist_ok=True)
    payload = {"second_game_matches_previous_prefix": duplicate,
               "games": result}
    (output / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("second game duplicates previous 39-ply prefix:", duplicate)
    for game in result:
        changed = [item for item in game["decisions"]
                   if item["with_vct"]["move"] != item["without_vct"]["move"]]
        mismatches = [item for item in game["decisions"]
                      if tuple(item["with_vct"]["move"]) != tuple(item["recorded"])]
        print(game["name"], "win", game["first_win"],
              "first opponent VCT", game["first_opponent_vct"],
              "VCT changes", [(x["ply"], x["with_vct"]["move"],
                                x["without_vct"]["move"]) for x in changed],
              "replay mismatches", [(x["ply"], x["recorded"],
                                      x["with_vct"]["move"]) for x in mismatches])


if __name__ == "__main__":
    main()
