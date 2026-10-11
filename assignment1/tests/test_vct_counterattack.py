"""用户棋谱：活三攻击不能忽略防守方的连续冲四反击。"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gomoku_ai import GomokuAI, VCT_LOSS
from gomoku_game import GomokuGame


MOVES = [(7, 7), (6, 6), (6, 7), (5, 7), (7, 5), (5, 8),
         (5, 6), (7, 8), (6, 5), (6, 8), (4, 8), (4, 7),
         (7, 4), (6, 9), (3, 6), (5, 10), (8, 7), (5, 9),
         (5, 11), (7, 9)]


class VctCounterattackTests(unittest.TestCase):
    def position(self):
        board = [[0] * 15 for _ in range(15)]
        for index, (row, col) in enumerate(MOVES):
            board[row][col] = 1 + index % 2
        return board

    def test_defences_include_remote_forcing_counterattack(self):
        for swap in (False, True):
            for rotate in (False, True):
                with self.subTest(swap=swap, rotate=rotate):
                    board = self.position()
                    if swap:
                        board = [[3 - v if v else 0 for v in row] for row in board]
                    if rotate:
                        board = [list(row) for row in zip(*board[::-1])]
                    attacker = 1 if swap else 2
                    move = (7, 5) if rotate else (9, 7)
                    ai = GomokuAI(attacker, 15, 5)
                    original = copy.deepcopy(board)
                    details = ai._fork_details(board, attacker, ai._all_empty_moves(board), None)
                    self.assertGreaterEqual(len(details), 2)
                    defences = ai._vct_defences(board, attacker, details, None)
                    self.assertIn(move, defences)
                    self.assertEqual(board, original)
                    board[move[0]][move[1]] = 3 - attacker
                    before_search = copy.deepcopy(board)
                    self.assertEqual(ai._vct_status(board, attacker, None, 4), VCT_LOSS)
                    self.assertEqual(board, before_search)

    def test_recorded_counterattack_is_forced_and_wins(self):
        game = GomokuGame(15, 5)
        for move in MOVES:
            game.play_move(*move)
        # 用独立规则引擎枚举一步胜点，核实两个唯一应手及最终活四。
        def wins(player):
            result = []
            for row in range(15):
                for col in range(15):
                    if game.board[row][col]:
                        continue
                    trial = copy.deepcopy(game)
                    trial.current_player = player
                    trial.play_move(row, col)
                    if trial.winner == player:
                        result.append((row, col))
            return result

        for attack, reply in [((9, 7), (10, 7)), ((7, 6), (7, 3))]:
            game.play_move(*attack)
            self.assertEqual(wins(1), [reply])
            self.assertEqual(wins(2), [])
            game.play_move(*reply)
        game.play_move(9, 8)
        self.assertEqual(wins(1), [(5, 4), (10, 9)])
        self.assertEqual(wins(2), [])
        game.play_move(5, 4)
        game.play_move(10, 9)
        self.assertEqual(game.winner, 1)


if __name__ == '__main__':
    unittest.main()
