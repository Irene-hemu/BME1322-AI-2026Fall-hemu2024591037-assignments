"""局部双威胁扫描与原全盘扫描的输出和成本对照。"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_loader import load_ai
from evaluation.run_iterations import quiet_openings


def main():
    old, _ = load_ai(ROOT / 'experiments/archive/historical_runs/E009_forcing_moves/candidate.py')
    new, _ = load_ai(ROOT / 'experiments/archive/historical_runs/E011_leaf_extension/selected.py')
    cases = [json.loads((ROOT / 'tests/fixtures/tactics_dev.json').read_text(encoding='utf-8'))[-1]]
    for n, k in ((15, 3), (15, 5), (11, 11)):
        for opening in quiet_openings(n, k, 2, 20261004):
            board = [[0] * n for _ in range(n)]
            for i, (r, c) in enumerate(opening['moves']):
                board[r][c] = 1 + i % 2
            cases.append({'id': opening['id'], 'board_size': n, 'win_length': k, 'board': board})
    rows = []
    for case in cases:
        samples = []
        for cls in (old, new):
            ai = cls(1, case['board_size'], case['win_length'])
            board = case['board']
            moves = ai._ordered_candidates(board, 2, ai._tactical_candidate_limit())
            times = []
            for _ in range(5):
                start = time.perf_counter()
                result = ai._fork_creators(board, 2, moves, None)
                times.append(time.perf_counter() - start)
            samples.append({'forks': result, 'seconds': times, 'median_seconds': statistics.median(times)})
        assert samples[0]['forks'] == samples[1]['forks']
        rows.append({'id': case['id'], 'old': samples[0], 'local': samples[1]})
    (ROOT / 'experiments/archive/historical_runs/E011_leaf_extension/local_scan.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print('local scans equal on', len(rows), 'positions;', 'sum medians', sum(r['old']['median_seconds'] for r in rows), sum(r['local']['median_seconds'] for r in rows))


if __name__ == '__main__':
    main()
