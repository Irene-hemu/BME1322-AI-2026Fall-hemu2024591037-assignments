"""将 OpenSpiel 的 MCTS 包装为课程 Gomoku AI Protocol v1。

这是 GUI/离线评测用的外部对手，不应复制到最终提交的 gomoku_ai.py。
需要可选依赖：python -m pip install open_spiel
"""

from __future__ import annotations

import random

NAME = "OpenSpiel MCTS（外部）"
# GUI 观察用的强度配置，刻意独立于作业 AI 的每步时限。
SMALL_BOARD_SIMULATIONS = 2_000
LARGE_BOARD_SIMULATIONS = 400
ROLLOUTS_PER_EVALUATION = 4


class GomokuAI:
    """使用高预算固定模拟次数的 OpenSpiel MCTS 外部观察对手。"""

    # GUI 据此只校验协议和合法性，不按课程作业时限中断这个外部观察工具。
    enforces_time_limit = False

    def __init__(self, player_id: int, board_size: int, win_length: int) -> None:
        if player_id not in (1, 2):
            raise ValueError("player_id 必须为 1 或 2")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.decision_reason = "OpenSpiel MCTS"
        self.last_completed_depth = "固定模拟"
        self.nodes_searched = "—"
        self.tactical_checks = "—"
        try:
            import pyspiel
            from open_spiel.python.algorithms import mcts
        except ImportError as exc:
            raise ImportError(
                "缺少 OpenSpiel。请执行：python -m pip install open_spiel"
            ) from exc
        self._pyspiel = pyspiel
        self._mcts = mcts
        self._game = pyspiel.load_game(
            "mnk", {"m": board_size, "n": board_size, "k": win_length}
        )
        # 15×15 的 400 次模拟覆盖开局全部合法着，并能继续比较有前景分支。
        self._simulations = (
            SMALL_BOARD_SIMULATIONS if board_size <= 9 else LARGE_BOARD_SIMULATIONS
        )

    def get_move(self, board, last_opponent_move, time_limit):
        if time_limit <= 0:
            raise ValueError("time_limit 必须大于 0")
        state = self._state_from_board(board)
        if state.is_terminal():
            raise ValueError("终局棋盘不能继续落子")
        bot = self._mcts.MCTSBot(
            self._game,
            uct_c=2.0,
            max_simulations=self._simulations,
            evaluator=self._mcts.RandomRolloutEvaluator(
                ROLLOUTS_PER_EVALUATION, random.Random(0)
            ),
            solve=True,
            random_state=random.Random(0),
        )
        action = bot.step(state)
        self.decision_reason = (
            f"OpenSpiel MCTS（{self._simulations} 次模拟，"
            f"每次评估 {ROLLOUTS_PER_EVALUATION} 条随机 rollout）"
        )
        return divmod(action, self.board_size)

    def _state_from_board(self, board):
        """从非终局棋盘重建 OpenSpiel 状态。

        课程协议只提供当前棋盘，未提供完整历史。对尚未结束的合法局面，
        依次交替放入黑、白已有棋子可得到同一占位状态；最终棋盘没有胜线，
        所以此重建过程不会提前终局。
        """
        if len(board) != self.board_size or any(len(row) != self.board_size for row in board):
            raise ValueError("board 尺寸与 board_size 不一致")
        black = []
        white = []
        for row, cells in enumerate(board):
            for col, cell in enumerate(cells):
                if cell == 1:
                    black.append(row * self.board_size + col)
                elif cell == 2:
                    white.append(row * self.board_size + col)
                elif cell != 0:
                    raise ValueError("board 只能包含 0、1、2")
        if not (len(black) == len(white) or len(black) == len(white) + 1):
            raise ValueError("棋盘不是合法的交替落子局面")
        state = self._game.new_initial_state()
        for index, black_action in enumerate(black):
            state.apply_action(black_action)
            if index < len(white):
                state.apply_action(white[index])
        return state
