"""按冻结配置运行配对比赛并生成可复查的原始记录与汇总。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evaluation.isolated_match import play_one_game_isolated  # noqa: E402
from evaluation.preflight import run_preflight  # noqa: E402
from ai_loader import load_ai  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _score(record: dict[str, Any], candidate_id: str) -> float | None:
    result = record["result"]
    if result["reason"] in {"runner_error", "interrupted"}:
        return None
    winner = result["winner"]
    if winner == 0:
        return 0.5
    candidate_color = 1 if record["players"]["black"] == candidate_id else 2
    return 1.0 if winner == candidate_color else 0.0


def _summarize(records: list[dict[str, Any]], candidate_id: str) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    violations: list[dict[str, Any]] = []
    for record in records:
        score = _score(record, candidate_id)
        config = record["config"]
        key = f"{config['board_size']}x{config['win_length']}"
        if score is None:
            continue
        groups[key].append(score)
        all_scores.append(score)
        if record["result"]["reason"] not in {f"{config['win_length']}-in-a-row", "board_full"}:
            violations.append({"game_id": record["evaluation_game_id"], "reason": record["result"]["reason"]})
    by_config = {
        key: {"games": len(values), "score": sum(values), "score_rate": sum(values) / len(values)}
        for key, values in sorted(groups.items())
    }
    return {
        "completed_games": len(all_scores),
        "score": sum(all_scores),
        "score_rate": sum(all_scores) / len(all_scores) if all_scores else None,
        "by_configuration": by_config,
        "violations": violations,
        "status": "pass" if all_scores and not violations else "evidence_insufficient",
    }


def _sample_configurations(suite: dict[str, Any]) -> list[dict[str, int]]:
    """从六个区间分层抽样，记录种子后每轮可精确复现。"""
    if "main_configurations" in suite:
        return suite["main_configurations"]
    spec = suite["rule_sampling"]
    rng = random.Random(spec["seed"])
    result: list[dict[str, int]] = []
    for stratum in spec["strata"]:
        for _ in range(100):
            n = rng.randint(*stratum["n_range"])
            mode = stratum["k"]
            k = 3 if mode == "minimum" else n if mode == "maximum" else rng.randint(3, n - 1)
            item = {"board_size": n, "win_length": k, "stratum": stratum["id"]}
            if (n, k) not in {(x["board_size"], x["win_length"]) for x in result}:
                result.append(item)
                break
        else:
            raise RuntimeError(f"无法从 {stratum['id']} 抽取不重复配置")
    return result


def _openings_for(config: dict[str, int], count: int, seed: int) -> list[dict[str, Any]]:
    """生成冻结于 manifest 的合法短开局；同一 seed 与规则总得到同一序列。"""
    n, k = config["board_size"], config["win_length"]
    rng = random.Random(f"{seed}:{n}:{k}")
    openings = []
    for index in range(count):
        cells = [(r, c) for r in range(n) for c in range(n)]
        # 轻度偏向中心，避免大量无信息的边角开局；仍由种子决定具体着法。
        center = (n - 1) / 2
        cells.sort(key=lambda move: (abs(move[0] - center) + abs(move[1] - center) + rng.random() * n / 2))
        moves = []
        for _ in range(4):
            choice = cells.pop(rng.randrange(min(len(cells), max(4, n))))
            moves.append([choice[0], choice[1]])
        openings.append({"id": f"{n}x{k}-r{index + 1:02d}", "moves": moves})
    return openings


def _report_markdown(manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    lines = [f"# 评测报告：{manifest['label']}", "", f"套件：`{manifest['suite']}`  ", f"候选：`{manifest['candidate']['name']}`  ", f"对手：`{manifest['opponent']['name']}`（{manifest['opponent_kind']}）", "", "| 规则 | 对局数 | 得分 | 得分率 |", "| --- | ---: | ---: | ---: |"]
    for key, item in summary["by_configuration"].items():
        lines.append(f"| `{key}` | {item['games']} | {item['score']:.1f} | {item['score_rate']:.3f} |")
    total = "未完成" if summary["score_rate"] is None else f"{summary['score_rate']:.3f}"
    lines.extend(["", f"总计：{summary['completed_games']} 局，得分率 {total}。", f"违规：{len(summary['violations'])}；结论：`{summary['status']}`。", "", "原始棋谱见 `games.json`，完整配置与哈希见 `manifest.json`。"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 MNK 配对评测套件")
    parser.add_argument("candidate", type=Path, help="待评测 AI 文件")
    parser.add_argument("opponent", type=Path, help="冻结基线、上一最佳版本或外部适配 AI")
    parser.add_argument("--suite", type=Path, default=PROJECT_DIR / "evaluation" / "configs" / "suite_v2.json")
    parser.add_argument("--label", required=True, help="实验或候选版本标签，例如 C01")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="每个配置只取冻结开局的前两项")
    parser.add_argument("--time", type=float, help="覆盖套件中的每步时间限制")
    parser.add_argument("--opponent-kind", choices=("project", "external"), default="project", help="外部 AI 可使用单独的较长时间预算")
    parser.add_argument("--external-time", type=float, help="覆盖外部 AI 的每步硬上限")
    args = parser.parse_args()

    candidate_path, opponent_path, suite_path = args.candidate.resolve(), args.opponent.resolve(), args.suite.resolve()
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    time_limit = args.time if args.time is not None else suite["time_limit_seconds"]
    if time_limit <= 0:
        raise ValueError("每步时限必须大于 0")
    opponent_time_limit = time_limit if args.opponent_kind == "project" else (args.external_time or suite.get("external_opponent_time_limit_seconds", 15.0))
    if opponent_time_limit <= 0:
        raise ValueError("外部 AI 时限必须大于 0")
    _, candidate_name = load_ai(candidate_path)
    _, opponent_name = load_ai(opponent_path)
    candidate_id = f"{args.label}:{candidate_path.stem}:{_sha256(candidate_path)[:12]}"
    opponent_id = f"{opponent_path.stem}:{_sha256(opponent_path)[:12]}"
    limit = suite["quick_openings_per_configuration"] if args.quick else suite["formal_openings_per_configuration"]
    configs = _sample_configurations(suite)
    generated_openings: dict[str, list[dict[str, Any]]] = {}
    records: list[dict[str, Any]] = []
    preflight = run_preflight(candidate_path, time_limit)
    if not preflight["passed"]:
        failed = [sample["id"] for sample in preflight["samples"] if not sample["passed"]]
        raise RuntimeError(f"候选未通过赛前检查：{', '.join(failed)}")

    for config in configs:
        key = f"{config['board_size']}x{config['win_length']}"
        if "opening_files" in suite:
            opening_path = (suite_path.parent.parent / suite["opening_files"][key]).resolve()
            openings = json.loads(opening_path.read_text(encoding="utf-8"))
        else:
            openings = _openings_for(config, limit, suite["rule_sampling"]["seed"])
        generated_openings[key] = openings[:limit]
        for opening in openings[:limit]:
            for candidate_is_black in (True, False):
                black_path, white_path = (candidate_path, opponent_path) if candidate_is_black else (opponent_path, candidate_path)
                black_id, white_id = (candidate_id, opponent_id) if candidate_is_black else (opponent_id, candidate_id)
                record = play_one_game_isolated(
                    black_path, white_path, board_size=config["board_size"], win_length=config["win_length"],
                    time_limit=time_limit, black_id=black_id, white_id=white_id,
                    black_time_limit=time_limit if candidate_is_black else opponent_time_limit,
                    white_time_limit=opponent_time_limit if candidate_is_black else time_limit,
                    opening_moves=[tuple(move) for move in opening["moves"]],
                )
                record["evaluation_game_id"] = f"{key}:{opening['id']}:{'candidate-black' if candidate_is_black else 'candidate-white'}"
                record["opening_id"] = opening["id"]
                records.append(record)

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1, "label": args.label, "suite": suite["suite_id"], "quick": args.quick,
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "time_limit_seconds": time_limit, "opponent_time_limit_seconds": opponent_time_limit, "opponent_kind": args.opponent_kind,
        "candidate": {"name": candidate_name, "path": str(candidate_path), "sha256": _sha256(candidate_path), "id": candidate_id},
        "opponent": {"name": opponent_name, "path": str(opponent_path), "sha256": _sha256(opponent_path), "id": opponent_id},
        "suite_path": str(suite_path), "suite_sha256": _sha256(suite_path),
        "sampled_configurations": configs, "openings": generated_openings,
        "preflight": {"passed": preflight["passed"], "cases_passed": preflight["cases_passed"], "cases_total": preflight["cases_total"]},
        "python": sys.version, "platform": platform.platform(),
    }
    summary = _summarize(records, candidate_id)
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "preflight.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "games.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(_report_markdown(manifest, summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
