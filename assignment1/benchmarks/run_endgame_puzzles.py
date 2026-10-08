"""在用户残局上记录 5 秒落子与有限 VCF 判断。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI
from benchmarks.endgame_puzzles import PUZZLES, board_for


def main():
    records = []
    for number, puzzle in PUZZLES.items():
        board = board_for(number)
        ai = GomokuAI(1, 15, 5)
        started = time.perf_counter()
        move = ai.get_move(board, None, 5.0)
        elapsed = time.perf_counter() - started
        probe = GomokuAI(1, 15, 5)
        probe.vcf_limit = max(4, puzzle["best"])
        vcf = probe._vcf_forced_win(board, 1, None, probe.vcf_limit)
        line_probe = GomokuAI(1, 15, 5)
        line = line_probe._shortest_forcing_line(
            board, 1, puzzle["best"], time.perf_counter() + 5.0)
        record = {
            "level": number, "name": puzzle["name"],
            "best_attacker_moves": puzzle["best"], "move": move,
            "elapsed": elapsed, "completed_depth": ai.last_completed_depth,
            "nodes": ai.nodes_searched, "reason": ai.decision_reason,
            "vcf_detected": vcf,
            "forcing_line": line,
        }
        records.append(record)
        print(record)
    output = Path(__file__).resolve().parents[1] / "experiments/archive/historical_runs/E021_user_endgames"
    output.mkdir(parents=True, exist_ok=True)
    (output / "baseline.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
