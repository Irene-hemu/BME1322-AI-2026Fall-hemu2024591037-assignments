"""重放棋谱，提取最后八手的直接胜点；不把模型解释当作搜索证明。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_loader import load_ai
from benchmarks.match_runner import replay_record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('games', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    cls, _ = load_ai(ROOT / 'gomoku_ai.py')
    result = []
    for game in json.loads(a.games.read_text(encoding='utf-8')):
        if any('error' in e for e in game['events']):
            continue
        replay_record(game)
        n, k = game['config']['board_size'], game['config']['win_length']
        board = [[0] * n for _ in range(n)]
        ai = cls(1, n, k)
        critical = []
        for e in game['events']:
            r, c = e['move']
            board[r][c] = e['player']
            if e['ply'] >= game['result']['moves'] - 7:
                empty = ai._all_empty_moves(board)
                critical.append({'ply': e['ply'], 'player': e['player'], 'move': e['move'],
                    'reason': e.get('telemetry', {}).get('reason'),
                    'depth': e.get('telemetry', {}).get('depth'),
                    'black_winning_points': ai._immediate_wins(board, 1, empty),
                    'white_winning_points': ai._immediate_wins(board, 2, empty),
                    'board': [''.join('.XO'[v] for v in row) for row in board]})
        result.append({'game_id': game['game_id'], 'config': game['config'], 'result': game['result'], 'critical_plies': critical})
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('replayed', len(result), 'games')


if __name__ == '__main__':
    main()
