"""准备着、叶端 VCT 干预与时间--深度的可恢复诊断。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BF = ROOT / "gomoku_ai.py"
X2 = ROOT / "experiments/refactor_candidates/X2_threat_relation_evaluation/gomoku_ai.py"
X3 = ROOT / "experiments/refactor_candidates/X3_leaf_vct/gomoku_ai.py"
X3_GAMES = ROOT / "experiments/refactor_candidates/X3_leaf_vct/E065_x3v_96games/games.json"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.GomokuAI


def transform(point, size, rotation):
    row, col = point
    for _ in range(rotation):
        row, col = col, size - 1 - row
    return row, col


def feature_cases():
    """构造落下一子后留下两个不同直接胜点的成熟准备着。"""
    seeds = [
        # (N, K, 交汇点, 己方已有子)
        (5, 3, (2, 0), ((2, 1), (0, 0))),
        (5, 4, (2, 0), ((2, 1), (2, 2), (0, 0), (1, 0))),
        (7, 5, (3, 0), ((3, 1), (3, 2), (3, 3), (0, 0), (1, 0), (2, 0))),
        (8, 6, (4, 0), ((4, 1), (4, 2), (4, 3), (4, 4),
                           (0, 0), (1, 0), (2, 0), (3, 0))),
    ]
    result = []
    for size, length, target, stones in seeds:
        for rotation in range(4):
            for player in (1, 2):
                board = [[0] * size for _ in range(size)]
                for point in stones:
                    row, col = transform(point, size, rotation)
                    board[row][col] = player
                result.append({
                    "id": f"mature-k{length}-r{rotation}-p{player}",
                    "board_size": size, "win_length": length,
                    "player": player, "board": board,
                    "expected": list(transform(target, size, rotation)),
                })
    return result


def run_move(cls, case, budget, leaf_vct=None):
    board = [row[:] for row in case["board"]]
    ai = cls(case["player"], case["board_size"], case["win_length"])
    if leaf_vct is not None:
        ai.use_leaf_vct = leaf_vct
    started = time.perf_counter()
    move = ai.get_move(board, None, budget)
    return {
        "move": list(move), "correct": list(move) == case["expected"],
        "input_unchanged": board == case["board"],
        "seconds": time.perf_counter() - started,
        "depth": ai.last_completed_depth, "nodes": ai.nodes_searched,
        "leaf_vct_calls": getattr(ai, "leaf_vct_calls", 0),
        "leaf_vct_wins": getattr(ai, "leaf_vct_wins", 0),
        "leaf_vct_seconds": getattr(ai, "leaf_vct_seconds", 0.0),
        "reason": ai.decision_reason,
    }


def proof_positions():
    games = json.loads(X3_GAMES.read_text(encoding="utf-8"))
    positions = {}
    for record in games:
        size, length = record["config"]["board_size"], record["config"]["win_length"]
        board = [[0] * size for _ in range(size)]
        for event in record["events"]:
            player = event["player"]
            telemetry = event.get("telemetry", {})
            if event["player_id"] == "candidate" and telemetry.get("leaf_vct_wins", 0):
                key = (size, length, player, tuple(cell for row in board for cell in row))
                positions.setdefault(key, {
                    "id": f"{record['game_id']}:ply{event['ply']}",
                    "board_size": size, "win_length": length, "player": player,
                    "board": [row[:] for row in board], "expected": event["move"],
                    "recorded_leaf_wins": telemetry["leaf_vct_wins"],
                })
            row, col = event["move"]
            board[row][col] = player
    return list(positions.values())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(rows):
    if not rows:
        return {}
    changed = [row for row in rows if row.get("vct_on", {}).get("move") != row.get("vct_off", {}).get("move")]
    return {
        "cases": len(rows), "move_changed": len(changed),
        "on_matches_recorded_move": sum(row["vct_on"]["move"] == row["expected"] for row in rows),
        "off_matches_recorded_move": sum(row["vct_off"]["move"] == row["expected"] for row in rows),
        "mean_on_depth": statistics.mean(row["vct_on"]["depth"] for row in rows),
        "mean_off_depth": statistics.mean(row["vct_off"]["depth"] for row in rows),
        "mean_on_seconds": statistics.mean(row["vct_on"]["seconds"] for row in rows),
        "mean_off_seconds": statistics.mean(row["vct_off"]["seconds"] for row in rows),
        "total_leaf_vct_seconds": sum(row["vct_on"]["leaf_vct_seconds"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget", type=float, default=5.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bf, x2, x3 = load(BF, "diag_bf"), load(X2, "diag_x2"), load(X3, "diag_x3")

    feature_path = args.output / "feature_cases.json"
    feature_rows = json.loads(feature_path.read_text(encoding="utf-8")) if args.resume and feature_path.exists() else []
    done = {row["id"] for row in feature_rows}
    for case in feature_cases():
        if case["id"] in done:
            continue
        row = {"id": case["id"], "expected": case["expected"], "budget_results": {}}
        for budget in (0.1, 1.0, args.budget):
            row["budget_results"][str(budget)] = {
                "BF": run_move(bf, case, budget),
                "X2_relation": run_move(x2, case, budget),
                "X3_leaf_vct": run_move(x3, case, budget),
            }
        feature_rows.append(row)
        write(feature_path, feature_rows)

    intervention_path = args.output / "leaf_vct_interventions.json"
    interventions = (json.loads(intervention_path.read_text(encoding="utf-8"))
                     if args.resume and intervention_path.exists() else [])
    done = {row["id"] for row in interventions}
    for case in proof_positions():
        if case["id"] in done:
            continue
        interventions.append({
            "id": case["id"], "expected": case["expected"],
            "recorded_leaf_wins": case["recorded_leaf_wins"],
            "vct_off": run_move(x3, case, args.budget, leaf_vct=False),
            "vct_on": run_move(x3, case, args.budget, leaf_vct=True),
        })
        write(intervention_path, interventions)

    write(args.output / "summary.json", {
        "feature_cases": len(feature_rows),
        "feature_correct": {
            name: {budget: sum(row["budget_results"][budget][name]["correct"] for row in feature_rows)
                   for budget in ("0.1", "1.0", str(args.budget))}
            for name in ("BF", "X2_relation", "X3_leaf_vct")},
        "leaf_vct_intervention": summarize(interventions),
    })


if __name__ == "__main__":
    main()
