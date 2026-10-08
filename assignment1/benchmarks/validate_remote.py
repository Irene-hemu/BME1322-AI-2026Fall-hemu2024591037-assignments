"""远距候选消融：相同预算、交换颜色、保存完整棋谱。"""
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI
from benchmarks.match_runner import play_one_game


class LocalAI(GomokuAI):
    def __init__(self, *args):
        super().__init__(*args)
        self.use_remote_candidates = False


class RemoteAI(GomokuAI):
    def __init__(self, *args):
        super().__init__(*args)
        self.use_remote_candidates = True


def main():
    result = {"protocol": [], "games": []}
    for n in range(5, 16):
        for k in range(3, n+1):
            for budget in (.005, .02):
                board = [[0]*n for _ in range(n)]
                board[n//2][n//2] = 1
                original = copy.deepcopy(board)
                ai = RemoteAI(2, n, k)
                start = time.perf_counter()
                move = ai.get_move(board, None, budget)
                elapsed = time.perf_counter()-start
                result["protocol"].append(dict(n=n, k=k, budget=budget, elapsed=elapsed,
                    valid=board[move[0]][move[1]] == 0 and board == original,
                    on_time=elapsed <= budget))
    for n, k in ((7, 4), (9, 5)):
        mid = n//2
        for opening in ([(mid, mid), (mid-1, mid)],
                        [(mid, mid), (mid-2, mid), (mid, mid+2), (mid+2, mid-1)]):
            for reverse in (False, True):
                classes = (LocalAI, RemoteAI) if reverse else (RemoteAI, LocalAI)
                names = ("local", "remote") if reverse else ("remote", "local")
                game = play_one_game(*classes, board_size=n, win_length=k,
                    time_limit=.05, black_id=names[0], white_id=names[1],
                    opening_moves=opening)
                result["games"].append(game)
    output = Path(__file__).resolve().parents[1]/"experiments/archive/historical_runs/E020_remote_forcing"
    output.mkdir(parents=True, exist_ok=True)
    (output/"validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("protocol", len(result["protocol"]), "invalid", sum(not x["valid"] for x in result["protocol"]),
          "late", sum(not x["on_time"] for x in result["protocol"]))
    for game in result["games"]:
        print(game["config"], game["players"], game["result"])


if __name__ == "__main__":
    main()
