"""Assignment 1 的 A3 搜索基线：MiniMax 与 Alpha-Beta。

本文件可被课程裁判直接按路径加载，因此只使用 Python 标准库，且不依赖
本项目的其他模块。普通 MiniMax 保留作正确性对照；正式 get_move 使用
Alpha-Beta 搜索。
"""

from __future__ import annotations

import time


NAME = "a3-alpha-beta-baseline"
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
WIN_SCORE = 10**18


class SearchTimeout(Exception):
    """内部搜索达到本步截止时间。"""


class GomokuAI:
    """符合 Gomoku AI Protocol v1 的广义五子棋搜索 AI。"""

    def __init__(self, player_id: int, board_size: int, win_length: int):
        if player_id not in (BLACK, WHITE):
            raise ValueError("player_id 必须为 1 或 2")
        if isinstance(board_size, bool) or not isinstance(board_size, int) or board_size < 3:
            raise ValueError("board_size 必须是至少为 3 的整数")
        if isinstance(win_length, bool) or not isinstance(win_length, int) or not 3 <= win_length <= board_size:
            raise ValueError("必须满足 3 <= win_length <= board_size")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.last_completed_depth = 0
        self.nodes_searched = 0
        self.tactical_checks = 0
        self.decision_reason = "尚未落子"

    def get_move(self, board, last_opponent_move, time_limit):
        """在给定时限内返回合法坐标，输入棋盘始终视为只读。"""
        self._validate_board(board)
        if time_limit <= 0:
            raise ValueError("time_limit 必须大于 0")
        # 每一步都从干净的统计状态开始。强制着直接返回时也不能显示上一手的搜索数据。
        self.last_completed_depth = 0
        self.nodes_searched = 0
        self.tactical_checks = 0
        self.decision_reason = "准备搜索"
        work_board = [row[:] for row in board]
        legal_moves = self._all_empty_moves(work_board)
        if not legal_moves:
            raise ValueError("棋盘没有合法落子")

        # 开局中心是题目允许的一般启发式；偶数边长选择四个中心之一。
        if len(legal_moves) == self.board_size * self.board_size:
            center = self.board_size // 2
            self.decision_reason = "开局中心启发式"
            return (center, center)

        # 这两类强制着必须在搜索前扫描全局，避免被普通候选筛选遗漏。
        own_wins = self._immediate_wins(work_board, self.player_id, legal_moves)
        if own_wins:
            self.decision_reason = "立即获胜"
            return own_wins[0]
        opponent = self._other_player(self.player_id)
        opponent_wins = self._immediate_wins(work_board, opponent, legal_moves)
        if opponent_wins:
            self.decision_reason = (
                "对手双威胁已形成，只能封堵一端"
                if len(opponent_wins) >= 2
                else "封堵对手一步获胜"
            )
            return opponent_wins[0]

        candidates = self._ordered_candidates(work_board, self.player_id, limit=self._candidate_limit())
        fallback = candidates[0] if candidates else legal_moves[0]
        # 给框架和返回操作留少量余量。A3 使用固定浅层；B3 再改为迭代加深。
        deadline = time.perf_counter() + max(0.001, time_limit * 0.90)
        # 只在有足够时限时进行一层战术前瞻。它专门防止“下一手制造两个
        # 直接胜点”的局面；截图中的失误正属于此类。候选数受限，且每轮检查
        # 截止时间，所以不会把全盘穷举加入每一次搜索。
        if time_limit >= 0.05:
            try:
                fork_creators = self._fork_creators(
                    work_board,
                    opponent,
                    self._ordered_candidates(work_board, opponent, limit=self._tactical_candidate_limit()),
                    deadline,
                )
                if fork_creators:
                    defensive_moves = self._defensive_candidates(candidates, fork_creators)
                    safe_moves = []
                    for move in defensive_moves:
                        row, col = move
                        work_board[row][col] = self.player_id
                        try:
                            remaining_forks = self._fork_creators(
                                work_board,
                                opponent,
                                self._ordered_candidates(
                                    work_board, opponent, limit=self._tactical_candidate_limit()
                                ),
                                deadline,
                            )
                        finally:
                            work_board[row][col] = EMPTY
                        if not remaining_forks:
                            safe_moves.append(move)
                    if safe_moves:
                        candidates = safe_moves
                        fallback = candidates[0]
                        self.decision_reason = "防止对手双威胁"
                    else:
                        self.decision_reason = "对手可制造双威胁，当前无完全防守"
            except SearchTimeout:
                self.decision_reason = "战术前瞻超时，使用候选着"
                return fallback
        depth = self._search_depth(time_limit)
        best_move = fallback
        best_score = -WIN_SCORE - 1
        try:
            for move in candidates:
                self._check_deadline(deadline)
                row, col = move
                work_board[row][col] = self.player_id
                try:
                    score = self._alphabeta_value(
                        work_board,
                        depth - 1,
                        self._other_player(self.player_id),
                        move,
                        self.player_id,
                        -WIN_SCORE,
                        WIN_SCORE,
                        deadline,
                        self._candidate_limit(),
                    )
                finally:
                    work_board[row][col] = EMPTY
                if score > best_score:
                    best_score = score
                    best_move = move
            self.last_completed_depth = depth
            if self.decision_reason == "准备搜索":
                self.decision_reason = "Alpha-Beta 搜索"
        except SearchTimeout:
            # 固定深度未完整完成时，返回已知合法的当前最佳根候选；不把它记录为完整深度结论。
            if self.decision_reason == "准备搜索":
                self.decision_reason = "Alpha-Beta 搜索超时，返回当前最佳着"
            pass
        return best_move

    def _search_depth(self, time_limit: float) -> int:
        if time_limit < 0.05:
            return 1
        return 3 if self.board_size <= 9 else 2

    def _candidate_limit(self) -> int:
        return 16 if self.board_size <= 9 else 12

    def _tactical_candidate_limit(self) -> int:
        """双威胁检查的候选上限，独立于主搜索的分支上限。"""
        return 24 if self.board_size <= 9 else 16

    def _validate_board(self, board) -> None:
        if not isinstance(board, list) or len(board) != self.board_size:
            raise ValueError("board 尺寸与 board_size 不一致")
        for row in board:
            if not isinstance(row, list) or len(row) != self.board_size:
                raise ValueError("board 必须是 N×N 二维列表")
            if any(cell not in (EMPTY, BLACK, WHITE) for cell in row):
                raise ValueError("board 只能包含 0、1、2")

    @staticmethod
    def _other_player(player: int) -> int:
        return WHITE if player == BLACK else BLACK

    def _all_empty_moves(self, board) -> list[tuple[int, int]]:
        return [
            (row, col)
            for row in range(self.board_size)
            for col in range(self.board_size)
            if board[row][col] == EMPTY
        ]

    def _ordered_candidates(self, board, player: int, limit: int | None) -> list[tuple[int, int]]:
        empties = self._all_empty_moves(board)
        occupied = [
            (row, col)
            for row in range(self.board_size)
            for col in range(self.board_size)
            if board[row][col] != EMPTY
        ]
        if not occupied:
            center = self.board_size // 2
            return [(center, center)]

        nearby = set()
        for row, col in occupied:
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    check_row, check_col = row + delta_row, col + delta_col
                    if 0 <= check_row < self.board_size and 0 <= check_col < self.board_size and board[check_row][check_col] == EMPTY:
                        nearby.add((check_row, check_col))
        candidates = list(nearby) if nearby else empties
        center = (self.board_size - 1) / 2

        def priority(move):
            row, col = move
            own_neighbors = 0
            opponent_neighbors = 0
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    if delta_row == 0 and delta_col == 0:
                        continue
                    check_row, check_col = row + delta_row, col + delta_col
                    if 0 <= check_row < self.board_size and 0 <= check_col < self.board_size:
                        if board[check_row][check_col] == player:
                            own_neighbors += 1
                        elif board[check_row][check_col] == self._other_player(player):
                            opponent_neighbors += 1
            distance = abs(row - center) + abs(col - center)
            return (-3 * own_neighbors - 2 * opponent_neighbors, distance, row, col)

        candidates.sort(key=priority)
        return candidates if limit is None else candidates[:limit]

    def _immediate_wins(self, board, player: int, moves: list[tuple[int, int]]) -> list[tuple[int, int]]:
        wins = []
        for row, col in moves:
            board[row][col] = player
            try:
                if self._is_win_from(board, row, col, player):
                    wins.append((row, col))
            finally:
                board[row][col] = EMPTY
        return wins

    def _fork_creators(self, board, player: int, moves: list[tuple[int, int]], deadline: float | None) -> list[tuple[int, int]]:
        """找出落下后会留下至少两个一步获胜点的候选着。

        这是一层很小的威胁空间搜索。它没有代替 Alpha-Beta，只在根节点把
        明确会输的候选排除出去。
        """
        creators = []
        for row, col in moves:
            self._check_tactical_deadline(deadline)
            if board[row][col] != EMPTY:
                continue
            board[row][col] = player
            try:
                follow_up_wins = self._immediate_wins(board, player, self._all_empty_moves(board))
                if len(follow_up_wins) >= 2:
                    creators.append((row, col))
            finally:
                board[row][col] = EMPTY
        return creators

    @staticmethod
    def _defensive_candidates(
        candidates: list[tuple[int, int]], fork_creators: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """保留原有排序，同时确保可直接占据威胁点的防守着被检查。"""
        result = list(candidates)
        for move in fork_creators:
            if move not in result:
                result.append(move)
        return result

    def _is_win_from(self, board, row: int, col: int, player: int) -> bool:
        for delta_row, delta_col in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                check_row, check_col = row + sign * delta_row, col + sign * delta_col
                while 0 <= check_row < self.board_size and 0 <= check_col < self.board_size and board[check_row][check_col] == player:
                    count += 1
                    check_row += sign * delta_row
                    check_col += sign * delta_col
            if count >= self.win_length:
                return True
        return False

    def _evaluate(self, board) -> int:
        """以 self.player_id 视角评分 K 长窗口；含双方棋子的窗口不计分。"""
        score = 0
        opponent = self._other_player(self.player_id)
        for delta_row, delta_col in DIRECTIONS:
            for row in range(self.board_size):
                for col in range(self.board_size):
                    end_row = row + (self.win_length - 1) * delta_row
                    end_col = col + (self.win_length - 1) * delta_col
                    if not (0 <= end_row < self.board_size and 0 <= end_col < self.board_size):
                        continue
                    own_count = 0
                    opponent_count = 0
                    for step in range(self.win_length):
                        cell = board[row + step * delta_row][col + step * delta_col]
                        own_count += cell == self.player_id
                        opponent_count += cell == opponent
                    if own_count and not opponent_count:
                        score += 10**own_count
                    elif opponent_count and not own_count:
                        score -= 10**opponent_count
        return score

    def _terminal_or_leaf(self, board, depth, last_move, last_player):
        if last_move is not None and self._is_win_from(board, last_move[0], last_move[1], last_player):
            return WIN_SCORE if last_player == self.player_id else -WIN_SCORE
        if depth == 0 or not self._all_empty_moves(board):
            return self._evaluate(board)
        return None

    def _check_deadline(self, deadline: float | None) -> None:
        self.nodes_searched += 1
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout

    def _check_tactical_deadline(self, deadline: float | None) -> None:
        """战术预检也受同一时限约束，但不计入 Alpha-Beta 搜索节点。"""
        self.tactical_checks += 1
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout

    def _minimax_value(self, board, depth, player_to_move, last_move, last_player, deadline=None, candidate_limit=None):
        """普通 MiniMax，供测试和学习对照；不由正式 get_move 调用。"""
        self._check_deadline(deadline)
        terminal = self._terminal_or_leaf(board, depth, last_move, last_player)
        if terminal is not None:
            return terminal
        moves = self._ordered_candidates(board, player_to_move, candidate_limit)
        if player_to_move == self.player_id:
            value = -WIN_SCORE
            for row, col in moves:
                board[row][col] = player_to_move
                try:
                    value = max(value, self._minimax_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, deadline, candidate_limit))
                finally:
                    board[row][col] = EMPTY
            return value
        value = WIN_SCORE
        for row, col in moves:
            board[row][col] = player_to_move
            try:
                value = min(value, self._minimax_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, deadline, candidate_limit))
            finally:
                board[row][col] = EMPTY
        return value

    def _alphabeta_value(self, board, depth, player_to_move, last_move, last_player, alpha, beta, deadline=None, candidate_limit=None):
        """与普通 MiniMax 使用同一候选与评估，只多出 alpha/beta 边界。"""
        self._check_deadline(deadline)
        terminal = self._terminal_or_leaf(board, depth, last_move, last_player)
        if terminal is not None:
            return terminal
        moves = self._ordered_candidates(board, player_to_move, candidate_limit)
        if player_to_move == self.player_id:
            value = -WIN_SCORE
            for row, col in moves:
                board[row][col] = player_to_move
                try:
                    value = max(value, self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit))
                finally:
                    board[row][col] = EMPTY
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = WIN_SCORE
        for row, col in moves:
            board[row][col] = player_to_move
            try:
                value = min(value, self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit))
            finally:
                board[row][col] = EMPTY
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value
