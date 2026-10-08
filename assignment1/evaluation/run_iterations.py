"""五轮探索实验。串行计时，逐局落盘；仅用于已知会返回的本项目 AI。

正式协议检查另用课程 arena 或 isolated_match。所有失败采样均保留。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_loader import load_ai
from benchmarks.match_runner import play_one_game, replay_record
from evaluation.run_suite import _openings_for
from gomoku_game import GomokuGame


def immediate_wins(game, player):
    """返回当前棋盘上指定一方的全部一步胜点，不改变棋盘。"""
    wins = []
    for r, c in game.legal_moves():
        game.board[r][c] = player
        if game.check_win_from(r, c, player):
            wins.append((r, c))
        game.board[r][c] = 0
    return wins


def has_one_move_double_threat(game, player):
    """判断指定一方能否下一手形成至少两个不同的一步胜点。"""
    for r, c in game.legal_moves():
        game.board[r][c] = player
        creates_fork = len(immediate_wins(game, player)) >= 2
        game.board[r][c] = 0
        if creates_fork:
            return True
    return False


def quiet_openings(n, k, count, seed):
    """排除直接强制战术的开局；旋转/镜像等价棋盘只取一份。"""
    if k == 3:
        # 一方只要已有一子，下一手通常就能形成两端胜点。K=3 使用空盘，
        # 由每个 opening id 派生的随机种子仍会产生独立对局。
        return [{'id': f'{n}x{k}-empty-{i + 1:02d}', 'moves': []}
                for i in range(count)]
    accepted, seen = [], set()
    for opening in _openings_for({'board_size': n, 'win_length': k}, count * 200, seed):
        game = GomokuGame(n, k)
        for move in opening['moves']:
            game.play_move(*move)
        if (immediate_wins(game, 1) or immediate_wins(game, 2)
                or has_one_move_double_threat(game, game.current_player)):
            continue
        board = game.board
        variants = []
        for _ in range(4):
            variants.extend([tuple(tuple(row) for row in board), tuple(tuple(reversed(row)) for row in board)])
            board = [list(row) for row in zip(*board[::-1])]
        key = min(variants)
        if key in seen:
            continue
        seen.add(key)
        accepted.append(opening)
        if len(accepted) == count:
            return accepted
    raise ValueError('无法生成足够的不等价安静开局')


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def identity(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def instrument(cls, telemetry):
    class Measured(cls):
        def get_move(self, board, last_opponent_move, time_limit):
            move = super().get_move(board, last_opponent_move, time_limit)
            telemetry.append({
                "player": self.player_id,
                "depth": getattr(self, "last_completed_depth", 0),
                "nodes": getattr(self, "nodes_searched", 0),
                "tt_hits": getattr(self, "tt_hits", 0),
                "extension_nodes": getattr(self, "extension_nodes", 0),
                "reason": getattr(self, "decision_reason", ""),
                "phase_seconds": dict(getattr(self, "phase_seconds", {})),
            })
            return move
    return Measured


def summarize(records):
    result = {}
    for key in sorted({f"{r['config']['board_size']}x{r['config']['win_length']}" for r in records}):
        games = [r for r in records if f"{r['config']['board_size']}x{r['config']['win_length']}" == key]
        wins = losses = draws = 0
        calls, violations = [], []
        for r in games:
            color = 1 if r['players']['black'] == 'candidate' else 2
            w = r['result']['winner']
            wins += w == color
            draws += w == 0
            losses += w not in (0, color)
            for e in r['events']:
                if e.get('error'):
                    violations.append({'game': r['game_id'], 'player_id': e['player_id'], 'error': e['error']})
                if not e.get('opening') and e['player_id'] == 'candidate':
                    calls.append(e)
        seconds = sorted(e['elapsed_seconds'] for e in calls)
        result[key] = {
            'games': len(games), 'wins': wins, 'losses': losses, 'draws': draws,
            'score_rate': (wins + .5 * draws) / len(games),
            'mean_moves': statistics.mean(r['result']['moves'] for r in games),
            'candidate_calls': len(calls),
            'mean_seconds': statistics.mean(seconds) if seconds else 0,
            'p95_seconds': seconds[min(len(seconds)-1, int(.95 * len(seconds)))] if seconds else 0,
            'max_seconds': max(seconds, default=0),
            'mean_depth': statistics.mean(e.get('telemetry', {}).get('depth', 0) for e in calls) if calls else 0,
            'zero_depth_calls': sum(e.get('telemetry', {}).get('depth', 0) == 0 for e in calls),
            'violations': violations,
            'unique_transcripts': len({str([e.get('move') for e in r['events']]) for r in games}),
        }
    return result


def probes(candidate, output):
    cls, _ = load_ai(candidate)
    cases = json.loads((ROOT / 'tests/fixtures/tactics_dev.json').read_text(encoding='utf-8'))
    rows = []
    for budget in (.01, .1, 1.0):
        for case in cases:
            for repeat in range(2):
                board = [r[:] for r in case['board']]
                ai = cls(case['player_to_move'], case['board_size'], case['win_length'])
                start = time.perf_counter()
                move = ai.get_move(board, case['last_opponent_move'], budget)
                elapsed = time.perf_counter() - start
                legal = type(move) is tuple and len(move) == 2 and all(type(v) is int for v in move) and all(0 <= v < case['board_size'] for v in move) and case['board'][move[0]][move[1]] == 0
                rows.append({'case': case['id'], 'budget': budget, 'repeat': repeat,
                    'move': move, 'correct': list(move) in case['acceptable_moves'],
                    'legal': legal, 'input_unchanged': board == case['board'],
                    'seconds': elapsed, 'timeout': elapsed > budget,
                    'depth': ai.last_completed_depth, 'nodes': ai.nodes_searched,
                    'phase_seconds': getattr(ai, 'phase_seconds', {}), 'reason': ai.decision_reason})
    write(output / 'probes.json', rows)
    return {str(b): {'correct': sum(r['correct'] for r in rows if r['budget'] == b),
        'samples': sum(r['budget'] == b for r in rows),
        'timeouts': sum(r['timeout'] for r in rows if r['budget'] == b),
        'max_seconds': max(r['seconds'] for r in rows if r['budget'] == b)} for b in (.01, .1, 1.0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('candidate', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--time', type=float, default=.1)
    p.add_argument('--openings', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261004)
    p.add_argument('--configs', default='5x3,7x4,9x5,15x3,11x11,15x5')
    p.add_argument('--skip-probes', action='store_true')
    p.add_argument('--empty', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    configs = [tuple(map(int, c.split('x'))) for c in a.configs.split(',')]
    opening_sets = {f'{n}x{k}': ([{'id': f'empty-{i}', 'moves': []} for i in range(a.openings)] if a.empty else quiet_openings(n, k, a.openings, a.seed)) for n, k in configs}
    write(a.output / 'manifest.json', {'started_utc': datetime.now(timezone.utc).isoformat(),
        'candidate': identity(a.candidate), 'reference': identity(a.reference),
        'script': identity(Path(__file__)), 'python': sys.version, 'platform': platform.platform(),
        'command': sys.argv, 'budget': a.time, 'seed': a.seed, 'openings': opening_sets,
        'scope': 'exploratory; trusted in-process AI; serial timing; timeouts counted as losses'})
    ca, _ = load_ai(a.candidate)
    cb, _ = load_ai(a.reference)
    probe_summary = {} if a.skip_probes else probes(a.candidate, a.output)
    print('probes', json.dumps(probe_summary), flush=True)
    records = []
    for n, k in configs:
        for opening in opening_sets[f'{n}x{k}']:
            for swap in (False, True):
                random.seed(f'{a.seed}:{n}:{k}:{opening["id"]}')
                telemetry = []
                c1, c2 = instrument(ca, telemetry), instrument(cb, telemetry)
                record = play_one_game(c2 if swap else c1, c1 if swap else c2,
                    board_size=n, win_length=k, time_limit=a.time,
                    black_id='reference' if swap else 'candidate', white_id='candidate' if swap else 'reference',
                    opening_moves=opening['moves'])
                for event, stats in zip((e for e in record['events'] if not e.get('opening')), telemetry):
                    event['telemetry'] = stats
                record['game_id'] = f'{n}x{k}:{opening["id"]}:{swap}'
                if all('error' not in e for e in record['events']):
                    replay_record(record)
                    record['replay_verified'] = True
                records.append(record)
                write(a.output / 'games.json', records)
                write(a.output / 'summary.json', {'probes': probe_summary, 'by_config': summarize(records)})
                print(record['game_id'], record['result'], flush=True)
    print(json.dumps(summarize(records)), flush=True)


if __name__ == '__main__':
    main()
