"""固定搜索树比较根节点 Alpha 的开关；无时间截断。"""
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_loader import load_ai
from evaluation.run_iterations import quiet_openings


def main():
    cls, _ = load_ai(ROOT / 'experiments/archive/historical_runs/E008_root_alpha/candidate.py')
    rows = []
    for n, k in ((5, 3), (5, 4), (7, 4), (7, 5)):
        for opening in quiet_openings(n, k, 3, 20261004):
            board = [[0] * n for _ in range(n)]
            for i, (r, c) in enumerate(opening['moves']):
                board[r][c] = 1 + i % 2
            original = copy.deepcopy(board)
            samples = []
            for enabled in (False, True):
                ai = cls(1, n, k)
                moves = ai._ordered_candidates(board, 1, ai._candidate_limit())
                start = time.perf_counter()
                move, value = ai._search_root(board, moves, 3, share_alpha=enabled)
                samples.append({'shared_alpha': enabled, 'move': move, 'value': value, 'nodes': ai.nodes_searched, 'seconds': time.perf_counter() - start})
                assert board == original
            assert samples[0]['move'] == samples[1]['move'] and samples[0]['value'] == samples[1]['value']
            rows.append({'N': n, 'K': k, 'opening': opening, 'depth': 3, 'samples': samples})
    path = ROOT / 'experiments/archive/historical_runs/E008_root_alpha/fixed_depth.json'
    path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print('12 positions: identical move/value; nodes', [sum(r['samples'][i]['nodes'] for r in rows) for i in (0, 1)])


if __name__ == '__main__':
    main()
