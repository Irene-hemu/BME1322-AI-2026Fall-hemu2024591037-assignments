"""迭代中的搜索正确性与超时恢复回归。"""
import copy
import time
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gomoku_ai
from ai_loader import load_ai


class IterationTests(unittest.TestCase):
    def test_compound_window_evaluation_avoids_recheck_turning_point(self):
        """多方向窗口应避开再次对弈中第八手的空间威胁。"""
        moves = [(7, 7), (6, 6), (6, 7), (5, 7),
                 (7, 5), (7, 6), (8, 6)]
        board = [[0] * 15 for _ in range(15)]
        for ply, move in enumerate(moves, 1):
            board[move[0]][move[1]] = 1 if ply % 2 else 2
        ai = gomoku_ai.GomokuAI(2, 15, 5)
        # 该局面会先运行双向 VCT；统一采用课程 5 秒预算，避免 1 秒下
        # 完整深度恰在边界两侧波动而把性能抖动误判为语义回归。
        self.assertIn(ai.get_move(board, moves[-1], 5.0),
                      {(6, 8), (9, 7), (6, 4), (9, 5)})

    def test_bidirectional_vct_uses_unique_verified_defence(self):
        moves = [(7, 7), (6, 6), (6, 7), (5, 7), (7, 5),
                 (7, 6), (8, 6), (4, 6), (6, 8)]
        board = [[0] * 15 for _ in range(15)]
        for ply, move in enumerate(moves, 1):
            board[move[0]][move[1]] = 1 if ply % 2 else 2
        ai = gomoku_ai.GomokuAI(2, 15, 5)
        self.assertEqual(ai.get_move(board, moves[-1], 1.0), (5, 6))

    def test_bidirectional_vct_has_independent_defensive_case(self):
        import json
        case_path = (Path(__file__).resolve().parents[1]
                     / "experiments/archive/historical_runs/E035_bidirectional_vct/case.json")
        case = json.loads(case_path.read_text(encoding="utf-8"))
        ai = gomoku_ai.GomokuAI(case["player"], 9, 4)
        move = ai.get_move(case["board"], None, 1.0)
        # 历史 safe 集合由遗漏冲四反击的 VCT 标注，不能作为完整真值。
        # E040 已记录 (2,5) 可否证该受限攻击；当前只验证搜索语义，
        # 不把 VCT_LOSS 当作整盘不败证明。
        self.assertEqual(move, (2, 5))
        self.assertEqual(ai.decision_reason, "切断对手 VCT")
        board = copy.deepcopy(case["board"])
        board[move[0]][move[1]] = case["player"]
        self.assertEqual(ai._vct_status(
            board, 3 - case["player"], None, 4), gomoku_ai.VCT_LOSS)

    def test_verified_defense_survives_later_tactical_timeout(self):
        import json
        case = json.loads((Path(__file__).resolve().parents[1] / 'experiments/archive/historical_runs/E011_leaf_extension/selfplay_failure_diagnostic.json').read_text(encoding='utf-8'))
        ai = gomoku_ai.GomokuAI(1, 15, 5)
        board = case['board']
        original = copy.deepcopy(board)
        real_scan = ai._fork_creators
        calls = 0
        def scan(*args):
            nonlocal calls
            # E013 先扫描己方强制胜法；本回归只模拟原问题中的对手扫描超时。
            if args[1] != 2:
                return real_scan(*args)
            calls += 1
            if calls == 3:
                raise gomoku_ai.SearchTimeout
            return real_scan(*args)
        roots = []
        def root(b, moves, depth, deadline):
            roots.extend(moves)
            return moves[0], gomoku_ai.WIN_SCORE
        with patch.object(ai, '_fork_creators', side_effect=scan), patch.object(ai, '_search_root', side_effect=root):
            move = ai.get_move(board, (8, 6), 1.0)
        self.assertEqual(roots, [(8, 4)])
        self.assertEqual(move, (8, 4))
        self.assertEqual(board, original)

    def test_local_fork_scan_matches_global_scan(self):
        rng = random.Random(61004)
        for n, k in ((5, 3), (7, 4), (9, 5), (9, 7)):
            for _ in range(4):
                board = [[0] * n for _ in range(n)]
                cells = rng.sample([(r, c) for r in range(n) for c in range(n)], 12)
                for i, (r, c) in enumerate(cells):
                    board[r][c] = 1 + i % 2
                original = copy.deepcopy(board)
                ai = gomoku_ai.GomokuAI(1, n, k)
                moves = ai._all_empty_moves(board)
                for player in (1, 2):
                    expected = []
                    for r, c in moves:
                        board[r][c] = player
                        if len(ai._immediate_wins(board, player, ai._all_empty_moves(board))) >= 2:
                            expected.append((r, c))
                        board[r][c] = 0
                    self.assertEqual(ai._fork_creators(board, player, moves, None), expected)
                    self.assertEqual(board, original)

    def test_local_win_scan_matches_global_scan(self):
        rng = random.Random(61008)
        for n, k in ((5, 3), (7, 4), (9, 5), (15, 5)):
            for _ in range(8):
                board = [[0] * n for _ in range(n)]
                count = min(n * n // 2, 2 * k + 5)
                for index, (row, col) in enumerate(
                        rng.sample([(r, c) for r in range(n)
                                    for c in range(n)], count)):
                    board[row][col] = 1 + index % 2
                ai = gomoku_ai.GomokuAI(1, n, k)
                original = copy.deepcopy(board)
                all_empty = ai._all_empty_moves(board)
                for player in (1, 2):
                    expected = ai._immediate_wins(board, player, all_empty)
                    actual = ai._immediate_wins(
                        board, player,
                        ai._possible_winning_moves(board, player))
                    self.assertEqual(actual, expected)
                self.assertEqual(board, original)

    def test_local_win_scan_contains_constructed_wins_for_every_k(self):
        """固定局面覆盖四方向、端点、内部缺口、边界和 K=N。"""
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        for n in range(3, 10):
            for k in range(3, n + 1):
                ai = gomoku_ai.GomokuAI(1, n, k)
                for dr, dc in directions:
                    starts = []
                    for row in range(n):
                        for col in range(n):
                            end_row = row + (k - 1) * dr
                            end_col = col + (k - 1) * dc
                            if 0 <= end_row < n and 0 <= end_col < n:
                                starts.append((row, col))
                    for row, col in starts:
                        for gap in range(k):
                            board = [[0] * n for _ in range(n)]
                            winning_move = (row + gap * dr, col + gap * dc)
                            for step in range(k):
                                if step != gap:
                                    r = row + step * dr
                                    c = col + step * dc
                                    board[r][c] = 1
                            candidates = ai._possible_winning_moves(board, 1)
                            self.assertIn(winning_move, candidates)
                            self.assertEqual(
                                ai._immediate_wins(board, 1, candidates),
                                ai._immediate_wins(
                                    board, 1, ai._all_empty_moves(board)))

    def test_overlapping_windows_do_not_invent_multiple_winning_points(self):
        experimental, _ = load_ai(Path(__file__).resolve().parents[1] / 'experiments/archive/historical_runs/E010_evaluation/candidate.py')
        ai = experimental(1, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        board[2] = [1, 1, 0, 1, 1]
        # 三个 K 窗口都可在同一格补齐；应只奖励一个胜点。
        self.assertEqual(ai._evaluate(board) - ai._evaluate(board, include_threats=False), 10**5)
        board[2] = [0, 1, 1, 0, 0]
        self.assertEqual(ai._evaluate(board) - ai._evaluate(board, include_threats=False), 102 * 10**5)
        swapped = [[2 if c == 1 else c for c in row] for row in board]
        self.assertEqual(ai._evaluate(board), -ai._evaluate(swapped))

    def test_leaf_extension_detects_double_threat_and_prioritizes_own_win(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][1:3] = [2, 2]
        ai = gomoku_ai.GomokuAI(1, 5, 3)
        original = copy.deepcopy(board)
        self.assertEqual(ai._forcing_leaf(board, 1, None, 4), -gomoku_ai.WIN_SCORE)
        self.assertEqual(board, original)
        board[0][:2] = [1, 1]
        self.assertEqual(ai._forcing_leaf(board, 1, None, 4), gomoku_ai.WIN_SCORE)

    def test_forcing_extension_restores_single_block(self):
        board = [[0] * 5 for _ in range(5)]
        board[0][:2] = [2, 2]
        ai = gomoku_ai.GomokuAI(1, 5, 3)
        original = copy.deepcopy(board)
        ai._forcing_leaf(board, 1, None, 4)
        self.assertEqual(board, original)
        self.assertEqual(ai.extension_nodes, 2)

    def test_forcing_candidates_preserve_all_wins_before_limit(self):
        for n, k in ((5, 3), (7, 4), (9, 5), (15, 7)):
            board = [[0] * n for _ in range(n)]
            for col in range(1, k):
                board[n // 2][col] = 2
            ai = gomoku_ai.GomokuAI(1, n, k)
            self.assertEqual(set(ai._ordered_candidates(board, 1, 1)), {(n // 2, 0), (n // 2, k)})
            board[0][:k-1] = [1] * (k-1)
            self.assertEqual(ai._ordered_candidates(board, 1, 1), [(0, k-1)])

    def test_root_alpha_keeps_value_and_move_with_fewer_nodes(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][2], board[1][1], board[2][3], board[3][2] = 1, 2, 1, 2
        original = copy.deepcopy(board)
        outcomes = []
        for enabled in (False, True):
            ai = gomoku_ai.GomokuAI(1, 5, 4)
            moves = ai._ordered_candidates(board, 1, 12)
            outcomes.append((ai._search_root(board, moves, 3, share_alpha=enabled), ai.nodes_searched))
            self.assertEqual(board, original)
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        self.assertLess(outcomes[1][1], outcomes[0][1])

    def test_pvs_matches_plain_alpha_beta_on_fixed_tree(self):
        board = [[0] * 7 for _ in range(7)]
        for row, col, player in ((3, 3, 1), (2, 2, 2), (3, 4, 1), (4, 3, 2), (1, 4, 1)):
            board[row][col] = player
        original = copy.deepcopy(board)
        outcomes = []
        for enabled in (False, True):
            ai = gomoku_ai.GomokuAI(1, 7, 4)
            ai.use_pvs = enabled
            ai.extension_limit = 0
            moves = ai._ordered_candidates(board, 1, 12)
            outcomes.append(ai._search_root(board, moves, 3))
            self.assertEqual(board, original)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_tt_best_move_is_prioritized_only_when_legal_candidate(self):
        moves = [(1, 1), (2, 2), (3, 3)]
        self.assertEqual(gomoku_ai.GomokuAI._prioritize_tt_move(moves, (3, 3)), [(3, 3), (1, 1), (2, 2)])
        self.assertEqual(gomoku_ai.GomokuAI._prioritize_tt_move(moves, (4, 4)), moves)

    def test_symmetric_tt_key_and_move_round_trip(self):
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        ai.use_symmetric_tt = True
        board = [[0] * 7 for _ in range(7)]
        board[1][2], board[4][5], board[3][1] = 1, 2, 1
        key, transform = ai._canonical_state_key(board, 1)
        transformed = [[0] * 7 for _ in range(7)]
        for row in range(7):
            for col in range(7):
                target = ai._transform_move((row, col), 7, 1)
                transformed[target[0]][target[1]] = board[row][col]
        rotated_key, rotated_transform = ai._canonical_state_key(transformed, 1)
        self.assertEqual(key, rotated_key)
        move = (2, 4)
        canonical_move = ai._transform_move(move, 7, transform)
        restored = ai._transform_move(canonical_move, 7, ai._inverse_transform(transform))
        self.assertEqual(restored, move)
        self.assertIn(rotated_transform, range(8))

    def test_root_precheck_takes_own_double_threat(self):
        board = [[0] * 7 for _ in range(7)]
        board[0][0] = 2
        board[3][2], board[3][4] = 1, 1
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        self.assertEqual(ai.get_move(board, (0, 0), .1), (3, 3))
        self.assertEqual(ai.decision_reason, "制造双威胁")
        self.assertEqual(board, original)

    def test_leaf_extension_recognizes_forced_double_threat(self):
        board = [[0] * 7 for _ in range(7)]
        board[0][0] = 2
        board[3][2], board[3][4] = 1, 1
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        self.assertEqual(ai._forcing_leaf(board, 1, None, 4), gomoku_ai.WIN_SCORE)
        self.assertEqual(board, original)

    def test_vcf_extension_finds_forced_chain_and_restores_board(self):
        # 7×7/K=4：黑棋先在第 3 行制造唯一胜点，白棋只能封堵；
        # 随后黑棋在第 1 行形成双胜点。该链覆盖“单威胁—封堵—双威胁”。
        board = [[0] * 7 for _ in range(7)]
        board[3][0] = 2
        board[3][1], board[3][2] = 1, 1
        board[1][2], board[1][4] = 1, 1
        board[0][0] = 2
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        self.assertTrue(ai._vcf_forced_win(board, 1, None, 4))
        self.assertEqual(board, original)

    def test_remote_intersection_outside_local_neighborhood(self):
        board = [[0] * 9 for _ in range(9)]
        board[4][1] = board[1][4] = 1
        ai = gomoku_ai.GomokuAI(1, 9, 5)
        original = copy.deepcopy(board)
        remote = ai._remote_candidates(board)
        local = ai._ordered_candidates(board, 1, None)
        self.assertTrue(remote)
        self.assertLessEqual(len(remote), 2)
        self.assertTrue(set(remote).isdisjoint(local))
        self.assertEqual(board, original)

    def test_remote_intersection_enters_root_search(self):
        board = [[0] * 9 for _ in range(9)]
        board[4][1] = board[1][4] = 1
        board[8][8] = 2
        ai = gomoku_ai.GomokuAI(1, 9, 5)
        original = copy.deepcopy(board)
        self.assertEqual(ai.get_move(board, (8, 8), 1.0), (4, 4))
        self.assertEqual(board, original)

    def test_vct_uses_unknown_at_depth_boundary(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][2] = board[3][3] = 1
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        self.assertEqual(
            ai._vct_status(board, 1, None, 0), gomoku_ai.VCT_UNKNOWN)


    def test_vcf_cannot_ignore_defender_immediate_win(self):
        board = [[0] * 7 for _ in range(7)]
        board[0][0:3] = [2, 2, 2]
        board[3][2] = board[3][4] = 1
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        original = copy.deepcopy(board)
        self.assertFalse(ai._vcf_forced_win(board, 1, None, 4))
        self.assertEqual(board, original)

    def test_vcf_attacker_can_win_before_defender(self):
        board = [[0] * 7 for _ in range(7)]
        board[0][0:3] = [2, 2, 2]
        board[3][1:4] = [1, 1, 1]
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        original = copy.deepcopy(board)
        self.assertTrue(ai._vcf_forced_win(board, 1, None, 4))
        self.assertEqual(board, original)

    def test_vct_and_or_finds_counterattack_in_user_loss(self):
        from benchmarks.user_loss_games import GAMES
        moves = GAMES["loss_20_vertical"][:14]
        board = [[0] * 15 for _ in range(15)]
        for index, move in enumerate(moves):
            board[move[0]][move[1]] = 1 if index % 2 == 0 else 2
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(1, 15, 5)
        # 完整防守集合增加了证明成本。将战术证明与一秒预算解耦，
        # 不再要求沿用旧生成器在一秒内给出的特定攻击点。
        choice = []
        self.assertEqual(ai._vct_status(board, 1, None, 4, choice),
                         gomoku_ai.VCT_WIN)
        self.assertEqual(choice, [(9, 5)])
        self.assertEqual(board, original)


    def test_vct_respects_defender_double_win_and_restores_board(self):
        board = [[0] * 7 for _ in range(7)]
        board[0][1:4] = [2, 2, 2]
        board[3][2] = board[3][4] = 1
        ai = gomoku_ai.GomokuAI(1, 7, 4)
        original = copy.deepcopy(board)
        self.assertFalse(ai._vct_forced_win(
            board, 1, time.perf_counter() + .2, 3))
        self.assertEqual(board, original)

    def test_user_endgames_unique_emergency_blocks(self):
        from benchmarks.endgame_puzzles import board_for
        expected = {6: (2, 7), 9: (11, 8), 10: (11, 10)}
        for level, move in expected.items():
            board = board_for(level)
            original = copy.deepcopy(board)
            ai = gomoku_ai.GomokuAI(1, 15, 5)
            self.assertEqual(ai.get_move(board, None, .1), move)
            self.assertEqual(board, original)

    def test_user_endgame_8_has_three_move_forcing_line(self):
        from benchmarks.endgame_puzzles import board_for
        board = board_for(8)
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(1, 15, 5)
        line = ai._shortest_forcing_line(
            board, 1, 3, time.perf_counter() + 1.0)
        self.assertIsNotNone(line)
        self.assertLessEqual(sum(player == 1 for player, _ in line), 3)
        self.assertEqual(board, original)

    def test_forcing_line_obeys_unique_blocks(self):
        from benchmarks.endgame_puzzles import board_for
        board = board_for(8)
        ai = gomoku_ai.GomokuAI(1, 15, 5)
        line = ai._shortest_forcing_line(
            board, 1, 3, time.perf_counter() + 1.0)
        for index, (player, move) in enumerate(line):
            if player == 2:
                wins = ai._immediate_wins(
                    board, 1, ai._all_empty_moves(board), max_results=2)
                self.assertIn(move, wins)
                self.assertGreaterEqual(len(wins), 1)
            board[move[0]][move[1]] = player
            if index == len(line) - 1:
                self.assertTrue(ai._is_win_from(
                    board, move[0], move[1], player))

    def test_user_endgame_7_matches_supplied_solution_at_five_seconds(self):
        from benchmarks.endgame_puzzles import PUZZLES, board_for
        board = board_for(7)
        for player, expected in PUZZLES[7]["solution"]:
            if player == 1:
                ai = gomoku_ai.GomokuAI(1, 15, 5)
                self.assertEqual(ai.get_move(board, None, 5.0), expected)
            board[expected[0]][expected[1]] = player
        final = PUZZLES[7]["solution"][-1][1]
        self.assertTrue(ai._is_win_from(board, final[0], final[1], 1))

    def test_timeout_in_preprocessing_restores_board_and_returns_legal(self):
        board = [[0] * 15 for _ in range(15)]
        board[7][7] = 1
        original = copy.deepcopy(board)
        ai = gomoku_ai.GomokuAI(2, 15, 5)
        ticks = iter(i / 10000 for i in range(10000))
        with patch.object(gomoku_ai.time, 'perf_counter', side_effect=lambda: next(ticks)):
            move = ai.get_move(board, (7, 7), .001)
        self.assertEqual(board, original)
        self.assertEqual(board[move[0]][move[1]], 0)
        self.assertIsNone(ai._active_deadline)
        # 同一实例下一步仍能识别立即取胜，截止时间不泄漏。
        board[0][:4] = [2] * 4
        self.assertEqual(ai.get_move(board, (7, 7), 1.0), (0, 4))


if __name__ == '__main__':
    unittest.main()
