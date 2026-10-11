"""在受控进程提前结束时恢复未完成的迭代对局。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "evaluation" / "run_iterations.py"
CANDIDATE = ROOT / "experiments" / "refactor_candidates" / "X3_leaf_vct" / "gomoku_ai.py"
REFERENCE = ROOT / "gomoku_ai.py"
OUTPUT = ROOT / "experiments" / "refactor_candidates" / "X3_leaf_vct" / "E065_x3v_96games"
EXPECTED_GAMES = 96


def completed_games() -> int:
    path = OUTPUT / "games.json"
    if not path.exists():
        return 0
    return len(json.loads(path.read_text(encoding="utf-8")))


def main() -> None:
    while completed_games() < EXPECTED_GAMES:
        command = [
            sys.executable, str(RUNNER), str(CANDIDATE), str(REFERENCE),
            "--output", str(OUTPUT), "--time", "5", "--openings", "2",
            "--seed", "20261020", "--resume",
        ]
        result = subprocess.run(command, cwd=ROOT, check=False)
        print(f"runner exited={result.returncode}; completed={completed_games()}/{EXPECTED_GAMES}", flush=True)
        if completed_games() < EXPECTED_GAMES:
            time.sleep(5)
    print("iteration tournament complete: 96/96", flush=True)


if __name__ == "__main__":
    main()
