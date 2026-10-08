"""分析用户提供的六局中等棋力对局。

输出只用于离线研究，不参与正式 AI 决策。重点记录高阶窗口、双威胁、
受限 VCT 证明和现版本在关键局面的选择。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.medium_opponent_games import AI_COLOR, GAMES
from gomoku_ai import GomokuAI, SearchTimeout


BLACK, WHITE = 1, 2
EXPECTED_WINNER = {
    "medium_1_white_win_28": WHITE,
    "medium_2_black_win_25": BLACK,
    "medium_3_black_win_17_ai_white": BLACK,
    "medium_4_white_win_40": WHITE,
    "medium_5_black_win_19": BLACK,
    "medium_6_black_win_27_ai_white": BLACK,
}
FLAGGED_PLIES = {
    "medium_1_white_win_28": (13, 14, 15, 16, 17),
    "medium_2_black_win_25": (10, 12, 14, 16),
    "medium_3_black_win_17_ai_white": (7, 9, 11, 13, 15),
    "medium_4_white_win_40": (26, 28, 29, 30, 31, 32),
    "medium_5_black_win_19": (8, 10, 12, 14, 16),
    "medium_6_black_win_27_ai_white": (13, 15, 17, 19, 21, 23, 25),
}


def replay_prefix(moves, plies):
    board = [[0] * 15 for _ in range(15)]
    for ply, (row, col) in enumerate(moves[:plies], 1):
        if board[row][col]:
            raise AssertionError(f"duplicate move at ply {ply}: {(row, col)}")
        board[row][col] = BLACK if ply % 2 else WHITE
    return board


def validate_game(name, moves):
    board = [[0] * 15 for _ in range(15)]
    probe = GomokuAI(BLACK, 15, 5)
    first_win = None
    for ply, move in enumerate(moves, 1):
        row, col = move
        if not (0 <= row < 15 and 0 <= col < 15) or board[row][col]:
            raise AssertionError((name, ply, move))
        player = BLACK if ply % 2 else WHITE
        board[row][col] = player
        if probe._is_win_from(board, row, col, player) and first_win is None:
            first_win = (ply, player)
    expected = EXPECTED_WINNER[name]
    if first_win != (len(moves), expected):
        raise AssertionError((name, "unexpected first win", first_win, len(moves), expected))
    return {"winner": expected, "first_win_ply": first_win[0]}


def window_profile(ai, board, player):
    """统计未被对方占据的 K 窗口及多方向高阶空间。"""
    opponent = 3 - player
    histogram = {str(n): 0 for n in range(1, 6)}
    supported_cells = {}
    for cells, dr, dc in ai._line_windows:
        values = [board[r][c] for r, c in cells]
        if opponent in values:
            continue
        stones = values.count(player)
        if stones:
            histogram[str(stones)] += 1
        if stones < 2:
            continue
        for r, c in cells:
            if board[r][c] == 0:
                supported_cells.setdefault((r, c), set()).add((dr, dc, stones))
    intersections = sum(
        len({(dr, dc) for dr, dc, stones in supports if stones >= 2}) >= 2
        for supports in supported_cells.values()
    )
    strong_intersections = sum(
        len({(dr, dc) for dr, dc, stones in supports if stones >= 3}) >= 2
        for supports in supported_cells.values()
    )
    return {
        "windows": histogram,
        "intersections_2plus": intersections,
        "intersections_3plus": strong_intersections,
    }


def tactical_profile(ai, board, player, budget=0.08):
    deadline = time.perf_counter() + budget
    result = {"immediate": [], "forks": [], "vct": False, "vct_move": None,
              "timed_out": False}
    try:
        empties = ai._all_empty_moves(board)
        result["immediate"] = ai._immediate_wins(board, player, empties, max_results=3)
        candidates = ai._ordered_candidates(board, player, ai._tactical_candidate_limit())
        result["forks"] = ai._fork_creators(board, player, candidates, deadline)[:6]
        choice = []
        result["vct"] = ai._vct_forced_win(board, player, deadline, 3, choice)
        result["vct_move"] = choice[0] if choice else None
    except SearchTimeout:
        result["timed_out"] = True
    return result


def current_choice(board, player):
    ai = GomokuAI(player, 15, 5)
    started = time.perf_counter()
    move = ai.get_move(board, None, 1.0)
    return {
        "move": move,
        "reason": ai.decision_reason,
        "depth": ai.last_completed_depth,
        "nodes": ai.nodes_searched,
        "seconds": round(time.perf_counter() - started, 6),
    }


def analyze_game(name, moves):
    validated = validate_game(name, moves)
    winner = validated["winner"]
    ai_color = AI_COLOR[name]
    snapshots = []
    for ply in FLAGGED_PLIES[name]:
        board = replay_prefix(moves, ply)
        probe = GomokuAI(ai_color, 15, 5)
        to_move = BLACK if ply % 2 == 0 else WHITE
        snapshots.append({
            "after_ply": ply,
            "next_player": to_move,
            "winner_profile": window_profile(probe, board, winner),
            "loser_profile": window_profile(probe, board, 3 - winner),
            "winner_tactics": tactical_profile(probe, board, winner),
            "loser_tactics": tactical_profile(probe, board, 3 - winner),
            "current_ai_choice": current_choice(board, ai_color)
            if to_move == ai_color else None,
            "recorded_next_move": moves[ply] if ply < len(moves) else None,
        })
    return {
        "name": name,
        "plies": len(moves),
        "ai_color": ai_color,
        **validated,
        "snapshots": snapshots,
    }


def main():
    analyses = [analyze_game(name, moves) for name, moves in GAMES.items()]
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E029_medium_games"
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(
        json.dumps(analyses, ensure_ascii=False, indent=2), encoding="utf-8")
    for game in analyses:
        print(f"{game['name']}: winner={game['winner']} plies={game['plies']} ai={game['ai_color']}")
        for snap in game["snapshots"]:
            wt = snap["winner_tactics"]
            choice = snap["current_ai_choice"]
            print(" ", snap["after_ply"], "winner forks", len(wt["forks"]),
                  "vct", wt["vct"], "timeout", wt["timed_out"],
                  "choice", choice and choice["move"],
                  "actual", snap["recorded_next_move"])


if __name__ == "__main__":
    main()
