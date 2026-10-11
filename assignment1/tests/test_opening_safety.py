"""独立规则穷举检查开局短强制胜筛查。"""
import copy
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gomoku_game import GomokuGame
from evaluation.opening_safety import forced_opening_attack, quiet_rejection
from evaluation.run_iterations import quiet_openings

class OpeningSafetyTests(unittest.TestCase):
    def test_rejects_recorded_forced_opening_and_preserves_state(self):
        moves=[(1,2),(3,1),(4,3),(5,2)]
        for swap in (False,True):
            for rotate in (False,True):
                game=GomokuGame(7,4)
                for move in moves:game.play_move(*move)
                if swap:game.board=[[3-v if v else 0 for v in row] for row in game.board]
                if rotate:game.board=[list(row) for row in zip(*game.board[::-1])]
                before=copy.deepcopy(game.__dict__)
                self.assertIsNotNone(quiet_rejection(game))
                self.assertEqual(before,game.__dict__)

    def test_agrees_with_independent_full_minimax_on_small_positions(self):
        rng=random.Random(431)
        def forced(game,attacker,turn,depth):
            if game.winner:return game.winner==attacker
            if game.is_finished or depth==0:return False
            answers=[]
            for move in game.legal_moves():
                child=copy.deepcopy(game);child.current_player=turn;child.play_move(*move)
                value=forced(child,attacker,3-turn,depth-1)
                if turn==attacker and value:return True
                if turn!=attacker and not value:return False
                answers.append(value)
            return all(answers) if turn!=attacker else any(answers)
        for _ in range(16):
            game=GomokuGame(3,3)
            for _ in range(4):game.play_move(*rng.choice(game.legal_moves()))
            for player in (1,2):
                self.assertEqual(forced_opening_attack(game,player) is not None,
                                 forced(game,player,player,5))

    def test_new_openings_are_reproducible_and_screened_for_both_colors(self):
        a=quiet_openings(7,4,3,20261011)
        self.assertEqual(a,quiet_openings(7,4,3,20261011))
        for opening in a:
            game=GomokuGame(7,4)
            for move in opening['moves']:game.play_move(*move)
            self.assertIsNone(quiet_rejection(game))
            self.assertIn('screening',opening)

    def test_immediate_win_and_terminal_position_are_rejected(self):
        game=GomokuGame(5,4)
        for move in [(2,0),(0,0),(2,1),(0,1),(2,2),(1,0)]:game.play_move(*move)
        self.assertIsNotNone(quiet_rejection(game))
        game.play_move(2,3)
        self.assertEqual(quiet_rejection(game)['reason'],'terminal_position')

if __name__=='__main__':unittest.main()
