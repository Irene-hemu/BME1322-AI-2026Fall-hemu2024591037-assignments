"""Summarize the frozen B0/BF matches and BF architecture-group ablations."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B0BF = ROOT / "experiments/final_evidence/01_baseline_comparison/results"
GROUPS = ROOT / "experiments/final_evidence/04_architecture_ablation/results"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_detail(path: Path, target: str) -> dict:
    games = load(path)
    totals = {"wins": 0, "losses": 0, "draws": 0}
    by_config = defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0})
    pairs = defaultdict(list)
    violations = 0
    for game in games:
        winner = game["result"]["winner"]
        winner_id = None if winner == 0 else game["players"]["black" if winner == 1 else "white"]
        outcome = "draws" if winner == 0 else ("wins" if winner_id == target else "losses")
        totals[outcome] += 1
        cfg = f'{game["config"]["board_size"]}x{game["config"]["win_length"]}'
        by_config[cfg][outcome] += 1
        opening = game["game_id"].rsplit(":", 1)[0]
        pairs[opening].append(outcome)
        violations += sum(bool(e.get("error")) for e in game["events"])
    pair_classes = {"target_sweeps": 0, "split": 0, "opponent_sweeps": 0, "with_draw": 0}
    for outcomes in pairs.values():
        if "draws" in outcomes:
            pair_classes["with_draw"] += 1
        elif outcomes.count("wins") == 2:
            pair_classes["target_sweeps"] += 1
        elif outcomes.count("losses") == 2:
            pair_classes["opponent_sweeps"] += 1
        else:
            pair_classes["split"] += 1
    return {"target": target, **totals, "by_config": dict(by_config),
            "opening_pair_classes": pair_classes, "violations": violations}


def perf(path: Path) -> dict:
    target = load(path)["target"]
    sample = target["samples"][0]
    return {"cases_passed": target["cases_passed"], "cases_total": target["cases_total"],
            "move": sample["move"], "depth": sample["median_completed_depth"],
            "nodes": sample["median_nodes"], "tactical_checks": sample["median_tactical_checks"],
            "seconds": sample["median_seconds"]}


def main():
    result = {
        "B0_vs_BF": {
            "first_12": paired_detail(B0BF / "expanded_quiet_matches/games.json", "candidate"),
            "five_openings_30": paired_detail(B0BF / "expanded_quiet_matches_5openings/games.json", "candidate"),
        },
        "group_ablation": {},
    }
    for source in sorted(GROUPS.glob("group_*.py")):
        name = source.stem
        folder = GROUPS / name
        result["group_ablation"][name] = {
            "correctness": perf(folder / "correctness.json"),
            "heavy": perf(folder / "heavy.json"),
            "vct_defense": perf(folder / "vct_defense.json"),
            "paired_core_candidate_is_ablated": paired_detail(folder / "paired_core/games.json", "candidate"),
        }
        extended = folder / "paired/games.json"
        if extended.exists():
            extended_games = load(extended)
            has_complete_9x5_pair = sum(
                game["config"]["board_size"] == 9 and game["config"]["win_length"] == 5
                for game in extended_games
            ) == 2
            if has_complete_9x5_pair:
                result["group_ablation"][name]["paired_extended_candidate_is_ablated"] = paired_detail(extended, "candidate")
    (GROUPS / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
