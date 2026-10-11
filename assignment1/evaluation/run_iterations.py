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
from evaluation.opening_safety import POLICY as OPENING_POLICY, quiet_rejection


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
    """排除双方五 ply 内强制胜的预置开局；旋转/镜像去重。"""
    if k == 3:
        # 一方只要已有一子，下一手通常就能形成两端胜点。K=3 使用空盘，
        # 重复空盘仅作为重复运行，不能视为独立开局样本。
        return [{'id': f'{n}x{k}-empty-{i + 1:02d}', 'moves': [],
                 'screening': 'empty-board-control', 'repeated_position': i > 0}
                for i in range(count)]
    accepted, seen = [], set()
    for opening in _openings_for({'board_size': n, 'win_length': k}, count * 200, seed):
        game = GomokuGame(n, k)
        for move in opening['moves']:
            game.play_move(*move)
        if quiet_rejection(game) is not None:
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
        accepted.append(dict(opening, screening=OPENING_POLICY))
        if len(accepted) == count:
            return accepted
    raise ValueError('无法生成足够的不等价安静开局')


def tactical_openings(n, k, count, seed):
    """生成带有一步胜点或一步双威胁的战术开局。"""
    if k >= 5:
        # 直接构造交替落子后的 k-1 连子，保证轮到黑方时存在一步胜点。
        out = []
        for i in range(count):
            row = min(n - 1, (n - k) // 2 + 1)
            start = max(0, (n - k) // 2)
            moves = []
            for j in range(k - 1):
                moves.append([row, start + j])
                block = [(0, c) for c in range(n) if not (0 == row and c >= start and c < start + k)]
                moves.append(list(block[(i + j) % len(block)]))
            out.append({'id': f'{n}x{k}-t{i + 1:02d}', 'moves': moves})
        return out
    accepted, seen = [], set()
    for opening in _openings_for({'board_size': n, 'win_length': k}, count * 1000, seed + 7919):
        game = GomokuGame(n, k)
        for move in opening['moves']:
            game.play_move(*move)
        # K 较大时四手通常还不会形成战术，继续补两手随机合法着法。
        if k >= 5:
            rng = random.Random(f'{seed}:{opening["id"]}:tactical')
            for _ in range(2):
                legal = game.legal_moves()
                if not legal:
                    break
                move = legal[rng.randrange(len(legal))]
                game.play_move(*move)
                opening['moves'].append(list(move))
        if not (immediate_wins(game, 1) or immediate_wins(game, 2)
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
        opening = dict(opening)
        opening['id'] = opening['id'].replace('-r', '-t')
        accepted.append(opening)
        if len(accepted) == count:
            return accepted
    raise ValueError('无法生成足够的不等价战术开局')


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def identity(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def normalized_sha256(path):
    """跨 Windows/Unix 换行恢复同一份 Python 源码时使用。"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
                "shared_state_updates": getattr(self, "shared_state_updates", 0),
                "shared_state_full_rebuilds": getattr(self, "shared_state_full_rebuilds", 0),
                "leaf_vct_calls": getattr(self, "leaf_vct_calls", 0),
                "leaf_vct_wins": getattr(self, "leaf_vct_wins", 0),
                "leaf_vct_seconds": getattr(self, "leaf_vct_seconds", 0.0),
                "reason": getattr(self, "decision_reason", ""),
                "phase_seconds": dict(getattr(self, "phase_seconds", {})),
                "decision_labels": decision_labels(
                    getattr(self, "decision_reason", ""),
                    getattr(self, "last_completed_depth", 0),
                    time_limit,
                ),
            })
            return move
    return Measured


def decision_labels(reason, completed_depth, time_limit):
    """将 AI 可观测的决策原因转为稳定的、可汇总的事实标签。

    这些标签只描述运行时发生的路径，不对着法质量作判断。根候选列表并非
    当前正式协议的遥测项，故不在这里推测其来源。
    """
    labels = []
    mapping = (
        ("立即获胜", "immediate_win"),
        ("封堵对手一步获胜", "mandatory_block"),
        ("双威胁已形成", "unavoidable_double_threat"),
        ("制造双威胁", "create_double_threat"),
        ("防止对手双威胁", "defend_double_threat"),
        ("强制攻击链", "vcf_attack"),
        ("VCT 强制攻击", "vct_attack"),
        ("切断对手 VCT", "vct_defense"),
        ("保留未被 VCT", "vct_unknown_retained"),
        ("迭代加深", "regular_search"),
        ("开局中心", "opening_heuristic"),
        ("预处理达到时限", "fallback_timeout"),
    )
    for needle, label in mapping:
        if needle in reason:
            labels.append(label)
    if not labels:
        labels.append("unclassified")
    if completed_depth == 0 and not any(label in labels for label in (
            "immediate_win", "mandatory_block", "unavoidable_double_threat",
            "create_double_threat", "defend_double_threat", "vcf_attack",
            "vct_attack", "vct_defense", "opening_heuristic")):
        labels.append("no_completed_regular_depth")
    if time_limit > 0 and "fallback_timeout" in labels:
        labels.append("budget_exhausted")
    return labels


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
        label_counts = {}
        for event in calls:
            for label in event.get("telemetry", {}).get("decision_labels", []):
                label_counts[label] = label_counts.get(label, 0) + 1
        paired = {}
        for record in games:
            opening_id = record["game_id"].rsplit(":", 1)[0]
            candidate_color = 1 if record['players']['black'] == 'candidate' else 2
            winner = record['result']['winner']
            score = 0.5 if winner == 0 else float(winner == candidate_color)
            paired.setdefault(opening_id, []).append(score)
        pair_outcomes = {"candidate_sweeps": 0, "split": 0, "candidate_swept": 0}
        for scores_for_opening in paired.values():
            if len(scores_for_opening) != 2:
                continue
            total = sum(scores_for_opening)
            if total == 2:
                pair_outcomes["candidate_sweeps"] += 1
            elif total == 0:
                pair_outcomes["candidate_swept"] += 1
            else:
                pair_outcomes["split"] += 1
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
            'decision_label_counts': label_counts,
            'paired_openings': len(paired),
            'paired_outcomes': pair_outcomes,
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
    p.add_argument('--configs', default='5x3,5x5,6x4,7x3,7x4,7x6,9x4,9x5,11x5,13x6,15x5,15x7')
    p.add_argument('--skip-probes', action='store_true')
    p.add_argument('--empty', action='store_true')
    p.add_argument('--opening-modes', default='quiet', help='默认仅安静开局；tactical 为独立战术诊断，不并入主棋力结果')
    p.add_argument('--resume', action='store_true',
                   help='从已有输出目录的 games.json 继续，跳过已完成对局')
    a = p.parse_args()
    configs = [tuple(map(int, c.split('x'))) for c in a.configs.split(',')]
    modes = [m.strip() for m in a.opening_modes.split(',') if m.strip()]
    if a.resume:
        manifest_path = a.output / 'manifest.json'
        if not manifest_path.exists():
            raise ValueError('--resume 需要已有 manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['candidate']['sha256'] != identity(a.candidate)['sha256']:
            raise ValueError('候选文件已变更，不能混入既有赛果')
        reference_matches = manifest['reference']['sha256'] == identity(a.reference)['sha256']
        reference_matches = reference_matches or (
            manifest['reference']['sha256'] == normalized_sha256(a.reference))
        if not reference_matches:
            raise ValueError('参考文件已变更，不能混入既有赛果')
        if manifest.get('opening_policy') != OPENING_POLICY:
            raise ValueError('开局筛选协议已改变；旧批次不可混入新规则，请使用新的输出目录')
        opening_sets = manifest['openings']
        records = (json.loads((a.output / 'games.json').read_text(encoding='utf-8'))
                   if (a.output / 'games.json').exists() else [])
        previous = json.loads((a.output / 'summary.json').read_text(encoding='utf-8')) if (a.output / 'summary.json').exists() else {}
        probe_summary = previous.get('probes', {})
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        opening_sets = {}
        for n, k in configs:
            if a.empty:
                opening_sets[f'{n}x{k}'] = [{'id': f'empty-{i}', 'moves': []} for i in range(a.openings)]
            else:
                generated = []
                for mode in modes:
                    if mode == 'quiet':
                        generated.extend(quiet_openings(n, k, a.openings, a.seed))
                    elif mode == 'tactical':
                        generated.extend(tactical_openings(n, k, a.openings, a.seed))
                    else:
                        raise ValueError(f'unknown opening mode: {mode}')
                opening_sets[f'{n}x{k}'] = generated
        write(a.output / 'manifest.json', {'started_utc': datetime.now(timezone.utc).isoformat(),
            'candidate': identity(a.candidate), 'reference': identity(a.reference),
            'script': identity(Path(__file__)), 'python': sys.version, 'platform': platform.platform(),
            'command': sys.argv, 'budget': a.time, 'seed': a.seed, 'openings': opening_sets,
            'opening_policy': OPENING_POLICY, 'opening_modes': modes,
            'scope': 'exploratory; trusted in-process AI; serial timing; timeouts counted as losses'})
        records = []
        probe_summary = {} if a.skip_probes else probes(a.candidate, a.output)
    ca, _ = load_ai(a.candidate)
    cb, _ = load_ai(a.reference)
    print('probes', json.dumps(probe_summary), flush=True)
    completed_ids = {record['game_id'] for record in records}
    for n, k in configs:
        for opening in opening_sets[f'{n}x{k}']:
            for swap in (False, True):
                random.seed(f'{a.seed}:{n}:{k}:{opening["id"]}')
                game_id = f"{n}x{k}:{opening['id']}:{swap}"
                if game_id in completed_ids:
                    continue
                telemetry = []
                c1, c2 = instrument(ca, telemetry), instrument(cb, telemetry)
                record = play_one_game(c2 if swap else c1, c1 if swap else c2,
                    board_size=n, win_length=k, time_limit=a.time,
                    black_id='reference' if swap else 'candidate', white_id='candidate' if swap else 'reference',
                    opening_moves=opening['moves'])
                for event, stats in zip((e for e in record['events'] if not e.get('opening')), telemetry):
                    event['telemetry'] = stats
                record['game_id'] = game_id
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
