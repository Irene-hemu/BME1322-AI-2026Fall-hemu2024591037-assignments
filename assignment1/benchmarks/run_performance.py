"""在固定战术局面上测量协议 AI 的用时、节点数和正确率。

该脚本衡量速度与回归题表现；棋力比较应另用 run_match.py 的交换先后手对局。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ai_loader import load_ai  # noqa: E402


def measure(ai_file: str, cases: list[dict], repeats: int, time_limit: float) -> dict:
    ai_class, name = load_ai(ai_file)
    samples = []
    correct = 0
    for case in cases:
        case_times = []
        case_nodes = []
        case_tactical_checks = []
        case_depths = []
        case_tt_hits = []
        case_vct_cache_hits = []
        case_phases = []
        chosen_move = None
        for _ in range(repeats):
            ai = ai_class(case["player_to_move"], case["board_size"], case["win_length"])
            board = [row[:] for row in case["board"]]
            start = time.perf_counter()
            chosen_move = ai.get_move(board, tuple(case["last_opponent_move"]) if case["last_opponent_move"] else None, time_limit)
            case_times.append(time.perf_counter() - start)
            nodes = getattr(ai, "nodes_searched", None)
            if isinstance(nodes, int):
                case_nodes.append(nodes)
            tactical_checks = getattr(ai, "tactical_checks", None)
            if isinstance(tactical_checks, int):
                case_tactical_checks.append(tactical_checks)
            depth = getattr(ai, "last_completed_depth", None)
            if isinstance(depth, int):
                case_depths.append(depth)
            tt_hits = getattr(ai, "tt_hits", None)
            if isinstance(tt_hits, int):
                case_tt_hits.append(tt_hits)
            vct_cache_hits = getattr(ai, "vct_cache_hits", None)
            if isinstance(vct_cache_hits, int):
                case_vct_cache_hits.append(vct_cache_hits)
            case_phases.append(dict(getattr(ai, "phase_seconds", {})))
        accepted = list(chosen_move) in case["acceptable_moves"]
        correct += accepted
        samples.append(
            {
                "id": case["id"],
                "move": list(chosen_move),
                "passed": accepted,
                "median_seconds": statistics.median(case_times),
                "max_seconds": max(case_times),
                "median_nodes": statistics.median(case_nodes) if case_nodes else None,
                "median_tactical_checks": statistics.median(case_tactical_checks) if case_tactical_checks else None,
                "median_completed_depth": statistics.median(case_depths) if case_depths else None,
                "median_tt_hits": statistics.median(case_tt_hits) if case_tt_hits else None,
                "median_vct_cache_hits": statistics.median(case_vct_cache_hits) if case_vct_cache_hits else None,
                "median_phase_seconds": {
                    phase: statistics.median(row.get(phase, 0.0) for row in case_phases)
                    for phase in sorted({phase for row in case_phases for phase in row})
                },
            }
        )
    all_times = [sample["median_seconds"] for sample in samples]
    return {
        "ai": name,
        "cases_passed": correct,
        "cases_total": len(cases),
        "median_seconds": statistics.median(all_times),
        "max_seconds": max(all_times),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="固定局面的性能与回归测试")
    parser.add_argument("ai_file")
    parser.add_argument("--reference", help="可选：与另一份协议 AI 对照")
    parser.add_argument("--fixtures", type=Path, default=PROJECT_DIR / "tests" / "fixtures" / "tactics_dev.json")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--time", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.time <= 0:
        raise ValueError("repeats 至少为 1，time 必须大于 0")

    cases = json.loads(args.fixtures.read_text(encoding="utf-8"))
    result = {"target": measure(args.ai_file, cases, args.repeats, args.time)}
    if args.reference:
        result["reference"] = measure(args.reference, cases, args.repeats, args.time)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
