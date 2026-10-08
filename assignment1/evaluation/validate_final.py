"""课程范围协议压力检查和教师裁判的 5 秒对局。"""
import copy
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_loader import load_ai


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/archive/historical_runs/E011_leaf_extension/final_validation')
    output = parser.parse_args().output
    output.mkdir(exist_ok=False)
    path = ROOT / 'gomoku_ai.py'
    cls, _ = load_ai(path)
    samples = []
    for n in range(5, 16):
        for k in range(3, n + 1):
            for budget in (.005, .05):
                board = [[0] * n for _ in range(n)]
                board[n // 2][n // 2] = 1
                original = copy.deepcopy(board)
                ai = cls(2, n, k)
                start = time.perf_counter()
                move = ai.get_move(board, (n // 2, n // 2), budget)
                seconds = time.perf_counter() - start
                valid = type(move) is tuple and len(move) == 2 and all(type(v) is int and 0 <= v < n for v in move) and board[move[0]][move[1]] == 0
                samples.append({'N': n, 'K': k, 'budget': budget, 'move': move, 'seconds': seconds,
                    'legal': valid, 'input_unchanged': original == board, 'timeout': seconds > budget})
    (output / 'protocol.json').write_text(json.dumps(samples, indent=2), encoding='utf-8')
    print('protocol', len(samples), 'violations', sum(not r['legal'] or not r['input_unchanged'] or r['timeout'] for r in samples), flush=True)
    tests = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-v'], capture_output=True, text=True, encoding='utf-8')
    (output / 'tests.txt').write_text(tests.stdout + tests.stderr, encoding='utf-8')
    assert tests.returncode == 0, tests.stderr
    results = []
    for n, k in ((5, 3), (9, 5), (15, 5)):
        argv = [str(ROOT.parent / 'assignment-1-code/arena.py'), str(path), str(ROOT / 'random_ai.py'), '--board', str(n), '--win', str(k), '--time', '5', '--games', '2']
        code = 'import random, runpy, sys; random.seed(20261004); sys.argv = ' + repr(argv) + '; runpy.run_path(sys.argv[0], run_name="__main__")'
        start = time.perf_counter()
        completed = subprocess.run([sys.executable, '-X', 'utf8', '-c', code], capture_output=True, text=True, encoding='utf-8', timeout=900)
        (output / f'official_{n}x{k}.txt').write_text(completed.stdout + completed.stderr, encoding='utf-8')
        results.append({'N': n, 'K': k, 'budget': 5, 'games': 2, 'seed': 20261004, 'argv': argv, 'returncode': completed.returncode, 'seconds': time.perf_counter() - start})
        print('official', n, k, completed.stdout.split('比赛结果')[-1], flush=True)
        assert completed.returncode == 0
    (output / 'manifest.json').write_text(json.dumps({'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'python': sys.version, 'platform': platform.platform(), 'official': results, 'tests_returncode': tests.returncode}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
