"""从用户残局开始，蓝方先行，同一算法执双方续弈若干手。"""
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI
from benchmarks.endgame_puzzles import PUZZLES, board_for


def play(level, time_limit=1.0, max_plies=10):
    board = board_for(level)
    initial = copy.deepcopy(board)
    ais = {1: GomokuAI(1, 15, 5), 2: GomokuAI(2, 15, 5)}
    player = 1
    last = {1: None, 2: None}
    events = []
    winner = 0
    for ply in range(1, max_plies + 1):
        ai = ais[player]
        started = time.perf_counter()
        move = ai.get_move(board, last[3-player], time_limit)
        elapsed = time.perf_counter() - started
        if board[move[0]][move[1]] != 0:
            raise AssertionError((level, ply, player, move))
        board[move[0]][move[1]] = player
        last[player] = move
        won = ai._is_win_from(board, move[0], move[1], player)
        events.append({
            "ply": ply, "player": player, "move": move,
            "reason": ai.decision_reason, "depth": ai.last_completed_depth,
            "nodes": ai.nodes_searched, "elapsed": elapsed, "win": won,
        })
        if won:
            winner = player
            break
        player = 3-player
    return {
        "level": level, "name": PUZZLES[level]["name"],
        "best_blue_moves": PUZZLES[level]["best"],
        "initial_board": initial, "events": events,
        "winner": winner, "final_board": board,
    }


def main():
    records = [play(level) for level in PUZZLES]
    for game in records:
        print("LEVEL", game["level"], game["name"], "winner", game["winner"])
        for event in game["events"]:
            print(event)
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E021_user_endgames"
    output.mkdir(parents=True, exist_ok=True)
    (output / "selfplay_1s.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
