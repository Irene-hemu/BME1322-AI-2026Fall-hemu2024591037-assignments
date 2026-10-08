"""冻结 B0/BF 的统一五秒合规、战术与总体对局验证。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_loader import load_ai


B0 = ROOT / "experiments" / "final_evidence" / "01_baseline_comparison" / "baselines" / "B0_early_alpha_beta.py"
BF = ROOT / "experiments" / "final_evidence" / "01_baseline_comparison" / "baselines" / "BF_current_hybrid.py"
TACTICS = ROOT / "tests" / "fixtures" / "tactics_dev.json"
VCT_CASE = ROOT / "tests" / "fixtures" / "vct_defense_5s.json"
MATCH_RUNNER = ROOT / "evaluation" / "run_iterations.py"
ABLATION = ROOT / "experiments" / "final_evidence" / "03_module_ablation" / "results"


def identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def legal(move, board) -> bool:
    return (
        type(move) is tuple
        and len(move) == 2
        and all(type(v) is int for v in move)
        and 0 <= move[0] < len(board)
        and 0 <= move[1] < len(board)
        and board[move[0]][move[1]] == 0
    )


def compliance(ai_paths: dict[str, Path]) -> list[dict]:
    rows = []
    for label, path in ai_paths.items():
        cls, name = load_ai(path)
        for n in range(5, 16):
            for k in range(3, n + 1):
                for budget in (0.005, 0.05):
                    board = [[0] * n for _ in range(n)]
                    board[n // 2][n // 2] = 1
                    before = copy.deepcopy(board)
                    ai = cls(2, n, k)
                    started = time.perf_counter()
                    error = None
                    try:
                        move = ai.get_move(board, (n // 2, n // 2), budget)
                    except BaseException as exc:
                        move, error = None, repr(exc)
                    seconds = time.perf_counter() - started
                    rows.append({
                        "version": label,
                        "name": name,
                        "N": n,
                        "K": k,
                        "budget_seconds": budget,
                        "move": list(move) if isinstance(move, tuple) else move,
                        "legal": legal(move, board),
                        "input_unchanged": board == before,
                        "seconds": seconds,
                        "timeout": seconds > budget,
                        "error": error,
                    })
    return rows


def tactics(ai_paths: dict[str, Path], repeats: int, budget: float) -> list[dict]:
    cases = json.loads(TACTICS.read_text(encoding="utf-8"))
    cases += json.loads(VCT_CASE.read_text(encoding="utf-8"))
    rows = []
    classes = {label: load_ai(path) for label, path in ai_paths.items()}
    for case in cases:
        for repeat in range(repeats):
            # 每次交替版本顺序，减少连续运行次序偏差。
            order = list(ai_paths)
            if repeat % 2:
                order.reverse()
            for label in order:
                cls, name = classes[label]
                board = [row[:] for row in case["board"]]
                before = copy.deepcopy(board)
                ai = cls(case["player_to_move"], case["board_size"], case["win_length"])
                started = time.perf_counter()
                error = None
                try:
                    last = tuple(case["last_opponent_move"]) if case["last_opponent_move"] else None
                    move = ai.get_move(board, last, budget)
                except BaseException as exc:
                    move, error = None, repr(exc)
                seconds = time.perf_counter() - started
                rows.append({
                    "case": case["id"],
                    "purpose": case.get("purpose", ""),
                    "version": label,
                    "name": name,
                    "repeat": repeat,
                    "budget_seconds": budget,
                    "move": list(move) if isinstance(move, tuple) else move,
                    "accepted": list(move) in case["acceptable_moves"] if isinstance(move, tuple) else False,
                    "legal": legal(move, board),
                    "input_unchanged": board == before,
                    "seconds": seconds,
                    "timeout": seconds > budget,
                    "error": error,
                    "completed_depth": getattr(ai, "last_completed_depth", None),
                    "nodes": getattr(ai, "nodes_searched", None),
                    "tactical_checks": getattr(ai, "tactical_checks", None),
                    "decision_reason": getattr(ai, "decision_reason", None),
                })
    return rows


def summarize_compliance(rows: list[dict]) -> dict:
    result = {}
    for version in sorted({row["version"] for row in rows}):
        subset = [row for row in rows if row["version"] == version]
        result[version] = {
            "samples": len(subset),
            "violations": sum(
                bool(row["error"]) or not row["legal"] or not row["input_unchanged"] or row["timeout"]
                for row in subset
            ),
            "max_seconds": max(row["seconds"] for row in subset),
        }
    return result


def summarize_tactics(rows: list[dict]) -> dict:
    result = {}
    for version in sorted({row["version"] for row in rows}):
        subset = [row for row in rows if row["version"] == version]
        per_case = {}
        for case in sorted({row["case"] for row in subset}):
            samples = [row for row in subset if row["case"] == case]
            per_case[case] = {
                "passed": sum(row["accepted"] for row in samples),
                "samples": len(samples),
                "moves": [row["move"] for row in samples],
                "median_seconds": statistics.median(row["seconds"] for row in samples),
                "median_depth": statistics.median(
                    row["completed_depth"] for row in samples if isinstance(row["completed_depth"], int)
                ),
                "median_nodes": statistics.median(
                    row["nodes"] for row in samples if isinstance(row["nodes"], int)
                ),
            }
        result[version] = {
            "passed_samples": sum(row["accepted"] for row in subset),
            "total_samples": len(subset),
            "violations": sum(
                bool(row["error"]) or not row["legal"] or not row["input_unchanged"] or row["timeout"]
                for row in subset
            ),
            "by_case": per_case,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--openings", type=int, default=1)
    parser.add_argument("--configs", default="5x3,7x4,9x4")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--skip-matches", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ai_paths = {"B0": B0, "BF": BF}
    manifest = {
        "schema_version": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "B0/BF strict five-second validation before refactoring",
        "python": sys.version,
        "platform": platform.platform(),
        "command": sys.argv,
        "budget_seconds": args.time,
        "tactic_repeats": args.repeats,
        "match_openings": args.openings,
        "match_configs": args.configs,
        "seed": args.seed,
        "versions": {label: identity(path) for label, path in ai_paths.items()},
        "runner": identity(Path(__file__)),
        "tactics_fixture": identity(TACTICS),
        "vct_fixture": identity(VCT_CASE),
        "final_ablation_manifest": identity(ABLATION / "matrix_manifest.json"),
        "final_ablation_summary": identity(ABLATION / "matrix_summary.json"),
    }
    write(args.output / "manifest.json", manifest)

    compliance_rows = compliance(ai_paths)
    write(args.output / "compliance.json", compliance_rows)
    print("compliance", summarize_compliance(compliance_rows), flush=True)

    tactic_rows = tactics(ai_paths, args.repeats, args.time)
    write(args.output / "tactics.json", tactic_rows)
    summary = {
        "compliance": summarize_compliance(compliance_rows),
        "tactics": summarize_tactics(tactic_rows),
        "matches": None,
        "final_ablation": {
            "path": str(ABLATION.resolve()),
            "base_hash_matches_BF": json.loads((ABLATION / "matrix_manifest.json").read_text(encoding="utf-8"))["source_runner_fixture_hashes"]["base"]["sha256"] == manifest["versions"]["BF"]["sha256"],
        },
    }
    write(args.output / "summary.json", summary)
    print("tactics", {v: (d["passed_samples"], d["total_samples"]) for v, d in summary["tactics"].items()}, flush=True)

    if not args.skip_matches:
        match_dir = args.output / "paired_matches"
        command = [
            sys.executable,
            str(MATCH_RUNNER),
            str(BF),
            str(B0),
            "--output", str(match_dir),
            "--time", str(args.time),
            "--openings", str(args.openings),
            "--seed", str(args.seed),
            "--configs", args.configs,
            "--skip-probes",
        ]
        completed = subprocess.run(command, cwd=ROOT.parent, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"paired match runner failed: {completed.returncode}")
        match_summary = json.loads((match_dir / "summary.json").read_text(encoding="utf-8"))
        summary["matches"] = match_summary
        write(args.output / "summary.json", summary)

    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
