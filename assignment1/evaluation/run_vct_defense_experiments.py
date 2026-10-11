"""E057：审计 VCT 必胜声明，并比较 BF 与 D1 的防守选择。

只使用小盘残局做穷举核验；它是独立参考求解器，不调用正式 AI 的候选、
窗口图或 VCT 函数。D1 对比仅改变“首个已验证防守立即返回”的根节点策略。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import random
import time
from functools import lru_cache
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
FORMAL_AI = PROJECT_DIR / "gomoku_ai.py"
D1_AI = PROJECT_DIR / "experiments" / "refactor_candidates" / "D1_vct_defense_selection" / "gomoku_ai.py"
OUT_DIR = PROJECT_DIR / "experiments" / "final_evidence" / "05_vct_defense_audit"


def load_class(path: Path):
    spec = importlib.util.spec_from_file_location(f"audit_{path.stem}_{hash(path)}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.GomokuAI


def other(player: int) -> int:
    return 3 - player


def win_from(board, row, col, player, k):
    n = len(board)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < n and 0 <= c < n and board[r][c] == player:
                count += 1
                r += sign * dr
                c += sign * dc
        if count >= k:
            return True
    return False


def exact_solver(board, player, k):
    """穷举返回当前行棋方能否强制胜：1 胜、0 和、-1 负。"""
    n = len(board)

    @lru_cache(maxsize=None)
    def solve(state, side):
        cells = list(state)
        moves = [i for i, value in enumerate(cells) if value == 0]
        if not moves:
            return 0
        saw_draw = False
        for index in moves:
            cells[index] = side
            row, col = divmod(index, n)
            grid = [cells[offset:offset + n] for offset in range(0, n * n, n)]
            if win_from(grid, row, col, side, k):
                cells[index] = 0
                return 1
            child = solve(tuple(cells), other(side))
            cells[index] = 0
            if child == -1:
                return 1
            if child == 0:
                saw_draw = True
        return 0 if saw_draw else -1

    return solve(tuple(cell for row in board for cell in row), player)


def random_nonterminal_state(rng, n, k, target_empties):
    cells = [(r, c) for r in range(n) for c in range(n)]
    while True:
        board = [[0] * n for _ in range(n)]
        player = 1
        last = None
        for row, col in rng.sample(cells, n * n - target_empties):
            board[row][col] = player
            if win_from(board, row, col, player, k):
                break
            last = (row, col)
            player = other(player)
        else:
            return board, player, last


def audit_vct_claims(ai_class, samples, seed):
    rng = random.Random(seed)
    records = []
    for _ in range(samples):
        board, player, last = random_nonterminal_state(rng, 5, 4, target_empties=7)
        ai = ai_class(player, 5, 4)
        choice = []
        status = ai._vct_status(copy.deepcopy(board), player, None, ai.vct_limit, choice)
        if status != 1:
            continue
        exact = exact_solver(board, player, 4)
        records.append({
            "board": board, "player_to_move": player, "last_move": last,
            "vct_choice": choice[0] if choice else None,
            "exact_result": {1: "win", 0: "draw", -1: "loss"}[exact],
        })
    return records


def run_decision_cases(bf_class, d1_class):
    case_path = PROJECT_DIR / "experiments" / "archive" / "historical_runs" / "E035_bidirectional_vct" / "case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    result = []
    for label, cls in (("BF", bf_class), ("D1", d1_class)):
        ai = cls(case["player"], 9, 4)
        started = time.perf_counter()
        move = ai.get_move(copy.deepcopy(case["board"]), None, 1.0)
        result.append({
            "version": label, "move": move, "reason": ai.decision_reason,
            "elapsed_seconds": time.perf_counter() - started,
            "completed_depth": ai.last_completed_depth,
            "nodes": ai.nodes_searched, "phase_seconds": ai.phase_seconds,
        })
    return {"case": "E035_bidirectional_vct", "results": result}


def historical_positions(limit):
    """从历史棋谱取得局面；是否触发当前 BF 由后续实际运行判断。"""
    positions = []
    for path in sorted((PROJECT_DIR / "evaluation" / "runs").glob("*/games.json")):
        try:
            games = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for game_index, game in enumerate(games):
            config = game.get("config", {})
            n, k = config.get("board_size"), config.get("win_length")
            if not isinstance(n, int) or not isinstance(k, int):
                continue
            board = [[0] * n for _ in range(n)]
            for event_index, event in enumerate(game.get("events", [])):
                if "player" not in event or "move" not in event:
                    continue
                player = event["player"]
                move = tuple(event["move"])
                if not (player in (1, 2) and len(move) == 2):
                    continue
                # 只用当前 BF 曾经可能运行过的中盘，避免把所有开局送入 1 秒复测。
                if (event.get("telemetry", {}).get("reason") == "切断对手 VCT"
                        and board[move[0]][move[1]] == 0):
                    positions.append({
                        "source": str(path.relative_to(PROJECT_DIR)),
                        "game_index": game_index,
                        "event_index": event_index,
                        "board": copy.deepcopy(board),
                        "player_to_move": player,
                        "last_opponent_move": None,
                        "board_size": n,
                        "win_length": k,
                    })
                    if len(positions) >= limit:
                        return positions
                board[move[0]][move[1]] = player
    return positions


def compare_historical_defences(bf_class, d1_class, limit):
    comparisons = []
    for position in historical_positions(limit):
        row = dict(position)
        row.pop("board")
        for label, cls in (("BF", bf_class), ("D1", d1_class)):
            ai = cls(position["player_to_move"], position["board_size"], position["win_length"])
            started = time.perf_counter()
            move = ai.get_move(copy.deepcopy(position["board"]), position["last_opponent_move"], 1.0)
            row[label] = {
                "move": move,
                "reason": ai.decision_reason,
                "elapsed_seconds": time.perf_counter() - started,
                "completed_depth": ai.last_completed_depth,
                "nodes": ai.nodes_searched,
                "phase_seconds": ai.phase_seconds,
            }
            verification_ai = bf_class(
                position["player_to_move"], position["board_size"], position["win_length"]
            )
            checked_board = copy.deepcopy(position["board"])
            checked_board[move[0]][move[1]] = position["player_to_move"]
            status = verification_ai._vct_status(
                checked_board, other(position["player_to_move"]), None,
                verification_ai.vct_limit
            )
            row[label]["opponent_vct_after_move"] = {
                1: "win", 0: "loss", -1: "unknown"
            }[status]
        comparisons.append(row)
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--historical-limit", type=int, default=12)
    args = parser.parse_args()
    bf_class = load_class(FORMAL_AI)
    d1_class = load_class(D1_AI)
    audit = audit_vct_claims(bf_class, args.samples, args.seed)
    payload = {
        "experiment": "E057_vct_defense_audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "formal_ai_sha256": hashlib.sha256(FORMAL_AI.read_bytes()).hexdigest(),
        "d1_adapter_sha256": hashlib.sha256(D1_AI.read_bytes()).hexdigest(),
        "audit_method": "5x5 K=4, 7 empty cells, exhaustive solver after each BF VCT WIN",
        "samples_requested": args.samples,
        "vct_wins_audited": len(audit),
        "counterexamples": [item for item in audit if item["exact_result"] != "win"],
        "audited_claims": audit,
        "d1_decision_case": run_decision_cases(bf_class, d1_class),
        "historical_defence_comparisons": compare_historical_defences(
            bf_class, d1_class, args.historical_limit
        ),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "vct_wins_audited": payload["vct_wins_audited"],
        "counterexamples": len(payload["counterexamples"]),
        "decision_case": payload["d1_decision_case"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
