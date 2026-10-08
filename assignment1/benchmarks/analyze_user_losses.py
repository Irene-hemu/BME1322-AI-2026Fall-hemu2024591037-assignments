"""逐手回放用户对局，定位白方最早可证明的直接强制链。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI, SearchTimeout
from benchmarks.user_loss_games import GAMES


def second_order_creators(board, player, deadline):
    """落子后留下至少两个双胜点制造点的准备着。"""
    ai = GomokuAI(player, 15, 5)
    candidates = ai._ordered_candidates(
        board, player, ai._tactical_candidate_limit())
    result = []
    for move in candidates:
        ai._check_tactical_deadline(deadline)
        board[move[0]][move[1]] = player
        try:
            opponent = 3 - player
            if ai._immediate_wins(
                    board, opponent, ai._all_empty_moves(board),
                    max_results=1):
                continue
            future = ai._fork_creators(
                board, player,
                ai._ordered_candidates(
                    board, player, ai._tactical_candidate_limit()),
                deadline)
            if len(future) >= 2:
                result.append({"move": move, "future_forks": future})
        finally:
            board[move[0]][move[1]] = 0
    return result


def replay(name, moves):
    board = [[0] * 15 for _ in range(15)]
    white_solver = GomokuAI(2, 15, 5)
    first_proof = None
    records = []
    winner = 0
    missed_forks = []
    for ply, move in enumerate(moves, 1):
        player = 1 if ply % 2 else 2
        if board[move[0]][move[1]]:
            raise AssertionError((name, ply, move))
        board[move[0]][move[1]] = player
        if white_solver._is_win_from(board, move[0], move[1], player):
            winner = player
        # 黑方刚落子后轮到白方，检查最长六个白方回合的直接威胁证明。
        if player == 1 and not winner:
            started = time.perf_counter()
            try:
                line = white_solver._shortest_forcing_line(
                    board, 2, 6, started + 0.5)
            except SearchTimeout:
                line = None
            if line and first_proof is None:
                first_proof = {
                    "after_ply": ply,
                    "line": line,
                    "white_moves": sum(p == 2 for p, _ in line),
                }
        # 白方落子后，记录它是否已形成下一手双胜点；这对应黑方上一手
        # 没有消除的直接战术准备。
        if player == 2 and not winner:
            probe = GomokuAI(2, 15, 5)
            forks = probe._fork_creators(
                board, 2, probe._all_empty_moves(board), None)
            if forks:
                missed_forks.append({"after_ply": ply, "creators": forks})
        records.append({"ply": ply, "player": player, "move": move})
    return {
        "name": name, "plies": len(moves), "winner": winner,
        "first_direct_forcing_proof": first_proof,
        "white_fork_opportunities": missed_forks,
        "records": records,
    }


def main():
    result = [replay(name, moves) for name, moves in GAMES.items()]
    for item in result:
        print(item["name"], "plies", item["plies"], "winner", item["winner"],
              "first proof", item["first_direct_forcing_proof"],
              "first fork", item["white_fork_opportunities"][:1])
    print("SECOND ORDER PROBES")
    probes = {
        "loss_36_before_black_13": ("loss_36_horizontal", 12),
        "loss_20_before_black_11": ("loss_20_vertical", 10),
        "loss_38_before_black_13": ("loss_38_vertical", 12),
    }
    for label, (name, prefix) in probes.items():
        board = [[0] * 15 for _ in range(15)]
        for ply, move in enumerate(GAMES[name][:prefix], 1):
            board[move[0]][move[1]] = 1 if ply % 2 else 2
        started = time.perf_counter()
        try:
            creators = second_order_creators(
                board, 2, started + 1.0)
            timed_out = False
        except SearchTimeout:
            creators, timed_out = [], True
        print(label, "seconds", round(time.perf_counter() - started, 4),
              "timeout", timed_out, "creators", creators)
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E022_user_losses"
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
