"""固定搜索树验证 PVS 的等值性，并记录节点数变化。"""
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
    cls, _ = load_ai(ROOT / 'gomoku_ai.py')
    rows = []
    for n, k in ((5, 3), (5, 4), (7, 4), (7, 5)):
        for opening in quiet_openings(n, k, 3, 20261005):
            board = [[0] * n for _ in range(n)]
            for index, (row, col) in enumerate(opening['moves']):
                board[row][col] = 1 + index % 2
            original = copy.deepcopy(board)
            samples = []
            for enabled in (False, True):
                ai = cls(1, n, k)
                ai.use_pvs = enabled
                ai.extension_limit = 0
                moves = ai._ordered_candidates(board, 1, ai._candidate_limit())
                started = time.perf_counter()
                move, value = ai._search_root(board, moves, 3)
                samples.append({
                    'pvs': enabled, 'move': move, 'value': value,
                    'nodes': ai.nodes_searched, 'tt_hits': ai.tt_hits,
                    'pvs_researches': ai.pvs_researches,
                    'seconds': time.perf_counter() - started,
                })
                assert board == original
            assert samples[0]['move'] == samples[1]['move']
            assert samples[0]['value'] == samples[1]['value']
            rows.append({'N': n, 'K': k, 'opening': opening, 'depth': 3, 'samples': samples})
    path = ROOT / 'experiments/archive/historical_runs/E012_pvs_tt_ordering/fixed_depth.json'
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    plain = sum(row['samples'][0]['nodes'] for row in rows)
    pvs = sum(row['samples'][1]['nodes'] for row in rows)
    iterative = []
    for row in rows:
        n, k = row['N'], row['K']
        board = [[0] * n for _ in range(n)]
        for index, (move_row, move_col) in enumerate(row['opening']['moves']):
            board[move_row][move_col] = 1 + index % 2
        samples = []
        for enabled in (False, True):
            ai = cls(1, n, k)
            ai.use_pvs = enabled
            move = ai.get_move(copy.deepcopy(board), row['opening']['moves'][-1], .1)
            samples.append({
                'pvs': enabled, 'move': move, 'depth': ai.last_completed_depth,
                'nodes': ai.nodes_searched, 'tt_hits': ai.tt_hits,
                'pvs_researches': ai.pvs_researches,
            })
        iterative.append({'N': n, 'K': k, 'opening': row['opening'], 'samples': samples})
    (ROOT / 'experiments/archive/historical_runs/E012_pvs_tt_ordering/iterative_budget.json').write_text(
        json.dumps(iterative, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    iterative_plain = sum(row['samples'][0]['nodes'] for row in iterative)
    iterative_pvs = sum(row['samples'][1]['nodes'] for row in iterative)
    print(json.dumps({
        'positions': len(rows), 'identical_move_and_value': True,
        'fixed_depth': {'plain_nodes': plain, 'pvs_nodes': pvs,
                        'node_reduction': (plain - pvs) / plain},
        'iterative_0.1_seconds': {
            'plain_nodes': iterative_plain, 'pvs_nodes': iterative_pvs,
            'node_reduction': (iterative_plain - iterative_pvs) / iterative_plain,
            'plain_depth_sum': sum(row['samples'][0]['depth'] for row in iterative),
            'pvs_depth_sum': sum(row['samples'][1]['depth'] for row in iterative),
            'same_move_count': sum(
                row['samples'][0]['move'] == row['samples'][1]['move'] for row in iterative
            ),
        },
        'pvs_researches': sum(row['samples'][1]['pvs_researches'] for row in rows),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
