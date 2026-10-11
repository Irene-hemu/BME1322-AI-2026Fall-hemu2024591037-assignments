"""Assignment 1：限时迭代加深、Alpha-Beta 与有限强制攻防延伸。

本文件可被课程裁判直接按路径加载，因此只使用 Python 标准库，且不依赖
本项目的其他模块。普通 MiniMax 保留作正确性对照；正式 get_move 使用
Alpha-Beta 搜索。
"""

from __future__ import annotations

import time


NAME = "vct-and-or-search"
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
WIN_SCORE = 10**18
VCT_LOSS, VCT_WIN, VCT_UNKNOWN = 0, 1, -1


class SearchTimeout(Exception):
    """内部搜索达到本步截止时间。"""


class _TrackedRow(list):
    """把既有搜索代码的单格落子同步到可回退的威胁状态。"""

    def __init__(self, values, state, row):
        super().__init__(values)
        self._state = state
        self._row = row

    def __setitem__(self, column, value):
        if isinstance(column, int):
            old = self[column]
            if old != value:
                self._state.apply(self._row, column, old, value)
        super().__setitem__(column, value)


class _ThreatState:
    """由 K 长窗口构成的增量状态；只更新本次落子影响的窗口。"""

    def __init__(self, ai, board):
        self.ai = ai
        self.grid = [row[:] for row in board]
        self.counts = []
        self.empties = []
        self.utility = [[0, 0] for _ in ai._line_windows]
        self.total = {BLACK: 0, WHITE: 0}
        self.win_refs = {BLACK: {}, WHITE: {}}
        self.edge_refs = {BLACK: {}, WHITE: {}}
        self.influence = [[set(ai._windows_by_cell[r][c])
                           for c in range(ai.board_size)]
                          for r in range(ai.board_size)]
        for index, (cells, dr, dc) in enumerate(ai._line_windows):
            row, col = cells[0]
            for r, c in ((row - dr, col - dc),
                         (row + ai.win_length * dr, col + ai.win_length * dc)):
                if 0 <= r < ai.board_size and 0 <= c < ai.board_size:
                    self.influence[r][c].add(index)
            values = [self.grid[r][c] for r, c in cells]
            self.counts.append((values.count(BLACK), values.count(WHITE), values.count(EMPTY)))
            self.empties.append({cell for cell in cells if self.grid[cell[0]][cell[1]] == EMPTY})
        self.updates = 0
        self.rebuilds = 1
        for index in range(len(ai._line_windows)):
            self._add_window(index)

    def _window_values(self, index):
        black, white, _empty = self.counts[index]
        return {BLACK: black, WHITE: white}

    def _open_ends(self, index):
        cells, dr, dc = self.ai._line_windows[index]
        row, col = cells[0]
        points = ((row - dr, col - dc),
                  (row + self.ai.win_length * dr, col + self.ai.win_length * dc))
        return sum(0 <= r < self.ai.board_size and 0 <= c < self.ai.board_size
                   and self.grid[r][c] == EMPTY for r, c in points)

    def _utility(self, index, player):
        stones = self._window_values(index)[player]
        if not stones or self._window_values(index)[self.ai._other_player(player)]:
            return 0
        return (10 ** stones) * (1 + self._open_ends(index))

    @staticmethod
    def _edge(first, second):
        return (first, second) if first < second else (second, first)

    def _remove_window(self, index):
        for player, slot in ((BLACK, 0), (WHITE, 1)):
            self.total[player] -= self.utility[index][slot]
            self.utility[index][slot] = 0
            opponent = self.ai._other_player(player)
            if self._window_values(index)[opponent]:
                continue
            empty = self.empties[index]
            if len(empty) == 1:
                cell = next(iter(empty))
                refs = self.win_refs[player]
                refs[cell] = refs.get(cell, 1) - 1
                if refs[cell] == 0:
                    del refs[cell]
            elif len(empty) == 2:
                key = self._edge(*tuple(empty))
                refs = self.edge_refs[player]
                refs[key] = refs.get(key, 1) - 1
                if refs[key] == 0:
                    del refs[key]

    def _add_window(self, index):
        for player, slot in ((BLACK, 0), (WHITE, 1)):
            value = self._utility(index, player)
            self.utility[index][slot] = value
            self.total[player] += value
            opponent = self.ai._other_player(player)
            if self._window_values(index)[opponent]:
                continue
            empty = self.empties[index]
            if len(empty) == 1:
                cell = next(iter(empty))
                refs = self.win_refs[player]
                refs[cell] = refs.get(cell, 0) + 1
            elif len(empty) == 2:
                key = self._edge(*tuple(empty))
                refs = self.edge_refs[player]
                refs[key] = refs.get(key, 0) + 1

    def apply(self, row, col, old, new):
        if self.grid[row][col] != old:
            raise AssertionError("威胁状态与搜索棋盘失同步")
        membership = self.ai._windows_by_cell[row][col]
        affected = self.influence[row][col]
        for index in affected:
            self._remove_window(index)
        for index in membership:
            black, white, empty = self.counts[index]
            if old == BLACK:
                black -= 1
            elif old == WHITE:
                white -= 1
            else:
                empty -= 1
                self.empties[index].remove((row, col))
            if new == BLACK:
                black += 1
            elif new == WHITE:
                white += 1
            else:
                empty += 1
                self.empties[index].add((row, col))
            self.counts[index] = (black, white, empty)
        self.grid[row][col] = new
        for index in affected:
            self._add_window(index)
        self.updates += 1

    def graph(self, player):
        adjacency = {}
        for first, second in self.edge_refs[player]:
            adjacency.setdefault(first, set()).add(second)
            adjacency.setdefault(second, set()).add(first)
        return set(self.win_refs[player]), adjacency

    def evaluate(self, player):
        opponent = self.ai._other_player(player)
        score = self.total[player] - self.total[opponent]
        if not self.ai.use_compound_evaluation:
            return score
        support = {player: {}, opponent: {}}
        for index, (cells, dr, dc) in enumerate(self.ai._line_windows):
            for side in (player, opponent):
                if self._window_values(index)[self.ai._other_player(side)]:
                    continue
                stones = self._window_values(index)[side]
                if stones < 2:
                    continue
                for cell in self.empties[index]:
                    directions = support[side].setdefault(cell, {})
                    directions[(dr, dc)] = max(directions.get((dr, dc), 0), 10 ** stones)
        return (score + self.ai._compound_support_utility(support[player])
                - self.ai._compound_support_utility(support[opponent])
                * self.ai.compound_defense_numerator // self.ai.compound_defense_denominator)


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
        self.tt_hits = 0
        self.pvs_researches = 0
        # PVS 只改变后续分支的搜索窗口；关闭它可与普通 Alpha-Beta 做等值对照。
        # 固定深度与真实限时测量均未显示 PVS 的稳定收益，因此默认关闭；
        # 保留开关与基准脚本，后续仅在走法排序显著增强时重新评估。
        self.use_pvs = False
        self._transposition_table = {}
        self._vct_table = {}
        self.vct_cache_hits = 0
        self.decision_reason = "尚未落子"
        self._active_deadline = None
        self.phase_seconds = {}
        self.extension_limit = 4
        self.vcf_limit = 4
        self.vct_limit = 4
        self.tactical_fraction = 0.25
        # 长时限下，强制攻防验证采用比例预算并设绝对上限，避免 5 秒预算
        # 被前置证明搜索线性吃满，把新增时间稳定留给迭代加深。
        self.tactical_cap_seconds = 0.50
        self.vct_attack_cap_seconds = 0.50
        self.vct_defense_cap_seconds = 1.50
        self.extension_nodes = 0
        # 根节点额外保留最多两个多方向远距交汇点，覆盖间隔布局。
        self.use_remote_candidates = True
        self.use_compound_evaluation = True
        self.compound_defense_numerator = 1
        self.compound_defense_denominator = 1
        self.use_opponent_vct_defense = True
        self.use_compound_vct_risk = True
        self.use_vct_attack_order = True
        self.use_vct_three_state = True
        self.use_vct_transposition = True
        self.use_local_win_scan = True
        self.use_compound_candidate_order = True
        self.use_window_graph_forks = True
        self.use_window_graph_details = True
        self.use_graph_defense_order = False
        self.use_symmetric_tt = False
        self.use_adaptive_time_reserve = True
        self.use_aspiration_windows = False
        self.aspiration_researches = 0
        self.use_killer_order = False
        self._killer_moves = {}
        self.use_progressive_width = False
        self.opponent_vct_fraction = 0.65
        self._line_windows = []
        self._windows_by_cell = [
            [[] for _ in range(board_size)] for _ in range(board_size)
        ]
        for dr, dc in DIRECTIONS:
            for row in range(board_size):
                for col in range(board_size):
                    end_row = row + (win_length - 1) * dr
                    end_col = col + (win_length - 1) * dc
                    if not (0 <= end_row < board_size and 0 <= end_col < board_size):
                        continue
                    cells = tuple((row + step * dr, col + step * dc)
                                  for step in range(win_length))
                    index = len(self._line_windows)
                    self._line_windows.append((cells, dr, dc))
                    for r, c in cells:
                        self._windows_by_cell[r][c].append(index)
        self._threat_state = None
        self.shared_state_updates = 0
        self.shared_state_full_rebuilds = 0

    def _make_tracked_board(self, board):
        """建立本次决策独占的棋盘与增量窗口状态。"""
        self._threat_state = _ThreatState(self, board)
        self.shared_state_full_rebuilds = self._threat_state.rebuilds
        return [_TrackedRow(row, self._threat_state, index)
                for index, row in enumerate(board)]

    def _poll_time(self):
        if self._active_deadline is not None and time.perf_counter() >= self._active_deadline:
            raise SearchTimeout

    def _set_phase(self, phase):
        now = time.perf_counter()
        if getattr(self, "_phase", None) is not None:
            self.phase_seconds[self._phase] = self.phase_seconds.get(self._phase, 0.0) + now - self._phase_start
        self._phase, self._phase_start = phase, now

    def get_move(self, board, last_opponent_move, time_limit):
        """在给定时限内返回合法坐标，输入棋盘始终视为只读。"""
        started = time.perf_counter()
        usable_time = self._usable_time(time_limit)
        self._active_deadline = started + usable_time
        self.phase_seconds = {}
        self._phase, self._phase_start = "preprocess", started
        self._fallback = None
        self.extension_nodes = 0
        try:
            return self._choose_move(board, last_opponent_move, time_limit)
        except SearchTimeout:
            if self._fallback is None:
                raise
            self.decision_reason = "预处理达到时限，返回合法候选"
            return self._fallback
        finally:
            if self._threat_state is not None:
                self.shared_state_updates = self._threat_state.updates
            self._set_phase(None)
            self._active_deadline = None

    def _usable_time(self, time_limit):
        """把随预算线性增长的保留时间限制在 50 ms 以内。"""
        if not self.use_adaptive_time_reserve:
            return max(0.0, time_limit * 0.90)
        short_call_floor = min(0.001, time_limit * 0.20)
        reserve = min(0.05, max(short_call_floor, time_limit * 0.03))
        return max(0.0, time_limit - reserve)

    def _choose_move(self, board, last_opponent_move, time_limit):
        self._validate_board(board)
        if time_limit <= 0:
            raise ValueError("time_limit 必须大于 0")
        # 每一步都从干净的统计状态开始。强制着直接返回时也不能显示上一手的搜索数据。
        self.last_completed_depth = 0
        self.nodes_searched = 0
        self.tactical_checks = 0
        self.tt_hits = 0
        self.pvs_researches = 0
        self.aspiration_researches = 0
        self._transposition_table = {}
        self._vct_table = {}
        self.vct_cache_hits = 0
        self._killer_moves = {}
        self.decision_reason = "准备搜索"
        work_board = self._make_tracked_board(board)
        legal_moves = self._all_empty_moves(work_board)
        if not legal_moves:
            raise ValueError("棋盘没有合法落子")
        self._fallback = legal_moves[0]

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
            # 唯一封堵有时也会启动己方的连续强制攻击。先记录该着法，
            # 再由统一的强制链求解器验证；双胜点已无法同时封堵。
            if len(opponent_wins) == 1 and time_limit >= 0.05:
                try:
                    line = self._shortest_forcing_line(
                        work_board, self.player_id, self.vcf_limit + 2,
                        min(self._active_deadline,
                            time.perf_counter() + time_limit * self.tactical_fraction),
                        forced_first=opponent_wins[0],
                    )
                    if line:
                        self.decision_reason = "封堵并启动强制攻击"
                        return line[0][1]
                except SearchTimeout:
                    pass
            self.decision_reason = (
                "对手双威胁已形成，只能封堵一端"
                if len(opponent_wins) >= 2
                else "封堵对手一步获胜"
            )
            return opponent_wins[0]

        candidates = self._ordered_candidates(work_board, self.player_id, limit=self._candidate_limit())
        fallback = candidates[0] if candidates else legal_moves[0]
        self._fallback = fallback
        if self.use_remote_candidates:
            # 只在根节点补充两个远距发展点，不挤掉已有战术候选。
            candidates += [m for m in self._remote_candidates(work_board)
                           if m not in candidates]
        # 所有预处理、战术检查和主搜索共享从入口开始计算的截止时间。
        deadline = self._active_deadline
        tactical_deadline = min(
            deadline,
            time.perf_counter() + min(
                time_limit * self.tactical_fraction,
                self.tactical_cap_seconds,
            ),
        )
        self._set_phase("tactical")
        # 只在有足够时限时进行一层战术前瞻。它专门防止“下一手制造两个
        # 直接胜点”的局面；截图中的失误正属于此类。候选数受限，且每轮检查
        # 截止时间，所以不会把全盘穷举加入每一次搜索。
        if time_limit >= 0.05:
            safe_moves = []
            try:
                # 形成两个不同的一步胜点后，对手只能封住其中之一，因此它和
                # “己方立即获胜”同属强制胜法。此前仅对对手做该扫描，会在浅
                # 搜索时把主动杀招交给静态评分处理。
                own_fork_creators = self._fork_creators(
                    work_board,
                    self.player_id,
                    self._ordered_candidates(work_board, self.player_id, limit=self._tactical_candidate_limit()),
                    tactical_deadline,
                )
                if own_fork_creators:
                    self.decision_reason = "制造双威胁"
                    return own_fork_creators[0]
                forcing_line = self._shortest_forcing_line(
                    work_board, self.player_id, self.vcf_limit + 2,
                    tactical_deadline,
                )
                if forcing_line:
                    self.decision_reason = "强制攻击链"
                    return forcing_line[0][1]
                fork_creators = self._fork_creators(
                    work_board,
                    opponent,
                    self._ordered_candidates(work_board, opponent, limit=self._tactical_candidate_limit()),
                    tactical_deadline,
                )
                if fork_creators:
                    defensive_moves = self._defensive_candidates(candidates, fork_creators)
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
                                tactical_deadline,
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
                        self.decision_reason = "候选范围内未找到完全防守"
            except SearchTimeout:
                # 已完整检查的防守候选仍有价值，不随下一候选超时而丢弃。
                if safe_moves:
                    candidates = safe_moves
                    fallback = safe_moves[0]
                    self.decision_reason = "防止对手双威胁"
                # 局部预检用尽预算不放弃主搜索；仅全局截止时才返回。
                if time.perf_counter() >= deadline:
                    if not safe_moves:
                        self.decision_reason = "战术前瞻超时，使用候选着"
                    return fallback
                if not safe_moves:
                    self.decision_reason = "战术预检预算用尽，继续主搜索"
        # VCF 与直接双威胁检查之后，再用独立小预算验证含活三分支的
        # AND/OR 威胁树。只有全部合法防守均可被击破时才直接采用。
        if time_limit >= 0.2 and not safe_moves:
            self._set_phase("vct_attack")
            vct_deadline = min(
                deadline,
                time.perf_counter() + min(
                    time_limit * 0.10,
                    self.vct_attack_cap_seconds,
                ),
            )
            try:
                choice = []
                if self._vct_forced_win(
                        work_board, self.player_id, vct_deadline,
                        self.vct_limit, choice):
                    self.decision_reason = "VCT 强制攻击"
                    return choice[0]
            except SearchTimeout:
                pass
        # 双向 VCT 防守：只有先证明对手当前存在受限 VCT，才为少量根候选
        # 逐一验证。完整否证对手威胁的第一着可直接采用；超时不视为安全。
        if (self.use_opponent_vct_defense and time_limit >= 0.2 and not safe_moves
                and self._has_vct_risk(work_board, opponent)):
            self._set_phase("vct_defense")
            defence_deadline = min(
                deadline,
                time.perf_counter() + min(
                    time_limit * self.opponent_vct_fraction,
                    self.vct_defense_cap_seconds,
                ),
            )
            unrefuted_moves = []
            try:
                opponent_choice = []
                if self._vct_forced_win(
                        work_board, opponent, defence_deadline,
                        self.vct_limit, opponent_choice):
                    defence_order = []
                    for move in opponent_choice + candidates:
                        if move not in defence_order:
                            defence_order.append(move)
                    for move in defence_order:
                        self._check_tactical_deadline(defence_deadline)
                        row, col = move
                        if work_board[row][col] != EMPTY:
                            continue
                        work_board[row][col] = self.player_id
                        try:
                            status = self._vct_status(
                                work_board, opponent, defence_deadline,
                                max(1, self.vct_limit - 1))
                            if status == VCT_LOSS:
                                self.decision_reason = "切断对手 VCT"
                                return move
                            if status == VCT_UNKNOWN:
                                unrefuted_moves.append(move)
                        finally:
                            work_board[row][col] = EMPTY
                    # 没有得到完整否证时仍可排除已证明继续输的候选；未知着
                    # 保持证明搜索给出的次序，等待常规搜索进一步比较。
                    if unrefuted_moves:
                        candidates = unrefuted_moves
                        fallback = unrefuted_moves[0]
                        self._fallback = fallback
                        self.decision_reason = "排除已证明的 VCT 败着"
            except SearchTimeout:
                if unrefuted_moves:
                    candidates = unrefuted_moves
                    fallback = unrefuted_moves[0]
                    self._fallback = fallback
                    self.decision_reason = "保留未被 VCT 证明击败的着法"
        self._set_phase("search")
        best_move = fallback
        try:
            # 迭代加深：只在一个完整深度全部完成后替换答案，因此时间耗尽
            # 时仍返回上一轮已验证的根节点选择。
            max_depth = len(legal_moves)
            previous_score = None
            for depth in range(1, max_depth + 1):
                root_moves = [best_move] + [move for move in candidates if move != best_move]
                if (self.use_aspiration_windows and previous_score is not None
                        and abs(previous_score) < WIN_SCORE):
                    margin = 20 * (10 ** max(2, self.win_length - 2))
                    low = max(-WIN_SCORE, previous_score - margin)
                    high = min(WIN_SCORE, previous_score + margin)
                    depth_best_move, depth_best_score = self._search_root(
                        work_board, root_moves, depth, deadline,
                        alpha_start=low, beta_limit=high)
                    if depth_best_score <= low or depth_best_score >= high:
                        self.aspiration_researches += 1
                        depth_best_move, depth_best_score = self._search_root(
                            work_board, root_moves, depth, deadline)
                else:
                    depth_best_move, depth_best_score = self._search_root(
                        work_board, root_moves, depth, deadline)
                best_move = depth_best_move
                previous_score = depth_best_score
                self.last_completed_depth = depth
                if abs(depth_best_score) >= WIN_SCORE:
                    break
            if self.decision_reason == "准备搜索":
                self.decision_reason = "Alpha-Beta 迭代加深"
        except SearchTimeout:
            # 未完成的深度不能覆盖上一轮完整结果。
            if self.decision_reason == "准备搜索":
                self.decision_reason = "Alpha-Beta 搜索超时，返回当前最佳着"
            pass
        return best_move

    def _search_root(self, board, moves, depth, deadline=None, share_alpha=True,
                     alpha_start=-WIN_SCORE, beta_limit=WIN_SCORE):
        """根节点共享下界，并对非首选着先作零窗口探测。"""
        best_move, best_score = moves[0], -WIN_SCORE - 1
        alpha = alpha_start
        for index, move in enumerate(moves):
            self._check_deadline(deadline)
            row, col = move
            board[row][col] = self.player_id
            try:
                if self.use_pvs and share_alpha and index:
                    # 已有根节点下界后，大多数候选不会超过它。先窄窗判断；
                    # 只有可能成为新最佳着时才重搜完整窗口。
                    score = self._alphabeta_value(
                        board, depth - 1, self._other_player(self.player_id), move,
                        self.player_id, alpha, min(beta_limit, alpha + 1), deadline,
                        self._candidate_limit(),
                    )
                    if alpha < score < beta_limit:
                        self.pvs_researches += 1
                        score = self._alphabeta_value(
                            board, depth - 1, self._other_player(self.player_id), move,
                            self.player_id, alpha, beta_limit, deadline, self._candidate_limit(),
                        )
                else:
                    score = self._alphabeta_value(
                        board, depth - 1, self._other_player(self.player_id), move,
                        self.player_id, alpha, beta_limit, deadline, self._candidate_limit(),
                    )
            finally:
                board[row][col] = EMPTY
            if score > best_score:
                best_move, best_score = move, score
            if share_alpha:
                alpha = max(alpha, best_score)
                if alpha >= beta_limit:
                    break
        return best_move, best_score

    def _candidate_limit(self) -> int:
        return 16 if self.board_size <= 9 else 12

    def _tactical_candidate_limit(self) -> int:
        """双威胁检查的候选上限，独立于主搜索的分支上限。

        该上限不能小于主搜索的上限：双威胁的落点常在已有棋串端部，
        邻接子数不高，容易排在普通进攻点之后。15×15 的 16 个候选会
        漏掉实战局面中的两个斜线延伸点，因此这里保留更宽的战术视野。
        """
        return 32 if self.board_size <= 9 else 48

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

    def _possible_winning_moves(self, board, player):
        """返回连续 K 子规则下一步胜点的安全超集。

        数学性质对 K>=2 成立：新落子若属于一条连续获胜线，则在线上
        至少邻接一个既有同色棋子。课程接口只接受 K>=3；保留 K<3 的
        全盘回退，避免未来放宽构造参数后静默套用错误前提。
        """
        if not self.use_local_win_scan or self.win_length < 3:
            return self._all_empty_moves(board)
        if self._threat_state is not None:
            # 这里保留邻域安全超集的语义；状态只提供候选加速，实际胜负仍由
            # _immediate_wins 逐点验证。
            nearby = set()
            for row in range(self.board_size):
                for col in range(self.board_size):
                    if board[row][col] != player:
                        continue
                    for delta_row in (-1, 0, 1):
                        for delta_col in (-1, 0, 1):
                            check_row, check_col = row + delta_row, col + delta_col
                            if (0 <= check_row < self.board_size
                                    and 0 <= check_col < self.board_size
                                    and board[check_row][check_col] == EMPTY):
                                nearby.add((check_row, check_col))
            return sorted(nearby)
        nearby = set()
        for row in range(self.board_size):
            for col in range(self.board_size):
                if board[row][col] != player:
                    continue
                for delta_row in (-1, 0, 1):
                    for delta_col in (-1, 0, 1):
                        check_row = row + delta_row
                        check_col = col + delta_col
                        if (0 <= check_row < self.board_size
                                and 0 <= check_col < self.board_size
                                and board[check_row][check_col] == EMPTY):
                            nearby.add((check_row, check_col))
        return sorted(nearby)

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
            self._poll_time()
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    check_row, check_col = row + delta_row, col + delta_col
                    if 0 <= check_row < self.board_size and 0 <= check_col < self.board_size and board[check_row][check_col] == EMPTY:
                        nearby.add((check_row, check_col))
        candidates = list(nearby) if nearby else empties
        center = (self.board_size - 1) / 2
        scores = {}
        opponent_graph = {}
        if self.use_graph_defense_order:
            _wins, opponent_graph = self._residual_two_graph(
                board, self._other_player(player))

        def priority(move):
            self._poll_time()
            row, col = move
            own_threat = self._move_threat_score(board, row, col, player)
            opponent_threat = self._move_threat_score(board, row, col, self._other_player(player))
            scores[move] = (own_threat, opponent_threat)
            compound = (self._candidate_compound_support(
                board, row, col, player)
                if self.use_compound_candidate_order else 0)
            defense_coverage = (self._fork_defense_coverage(
                opponent_graph, move)
                if self.use_graph_defense_order else 0)
            distance = abs(row - center) + abs(col - center)
            # 对手的威胁略优先，避免在双方都有发展着时漏防；强制胜负
            # 已在 get_move 的全盘扫描中单独处理。
            return (-max(own_threat, opponent_threat * 11 // 10),
                    -defense_coverage, -compound, -own_threat,
                    distance, row, col)

        candidates.sort(key=priority)
        # K>=3 的直接胜点必邻接已有己子，因此上述邻域覆盖全部直接胜点。
        # 自己能赢时不必防守；否则对手的胜点不得被普通候选上限截掉。
        wins = [move for move in candidates if scores[move][0] >= 10**12]
        if wins:
            return wins
        blocks = [move for move in candidates if scores[move][1] >= 10**12]
        if blocks:
            return blocks
        return candidates if limit is None else candidates[:limit]

    def _candidate_compound_support(self, board, row, col, player):
        """返回候选点双方的次强方向支持，仅用于同级着法排序。"""
        values = []
        for side in (player, self._other_player(player)):
            by_direction = {}
            enemy = self._other_player(side)
            for index in self._windows_by_cell[row][col]:
                cells, dr, dc = self._line_windows[index]
                occupants = [board[r][c] for r, c in cells]
                if enemy in occupants:
                    continue
                count = occupants.count(side)
                if count:
                    by_direction[(dr, dc)] = max(
                        by_direction.get((dr, dc), 0), 10 ** count)
            strongest = sorted(by_direction.values(), reverse=True)
            values.append(strongest[1] if len(strongest) >= 2 else 0)
        return max(values[0], values[1] * 11 // 10)

    def _move_threat_score(self, board, row, col, player):
        """假设 player 落在空位后的通用连线紧迫度，适用于任意 K。"""
        score = 0
        for delta_row, delta_col in DIRECTIONS:
            count = 1
            open_ends = 0
            for sign in (1, -1):
                check_row, check_col = row + sign * delta_row, col + sign * delta_col
                while 0 <= check_row < self.board_size and 0 <= check_col < self.board_size and board[check_row][check_col] == player:
                    count += 1
                    check_row += sign * delta_row
                    check_col += sign * delta_col
                if 0 <= check_row < self.board_size and 0 <= check_col < self.board_size and board[check_row][check_col] == EMPTY:
                    open_ends += 1
            missing = self.win_length - count
            if missing <= 0:
                score += 10**12
            elif open_ends:
                # 越接近 K 连、开放端越多，优先级越高；指数与 K 无关，
                # 因而 K=3 到 K=N 的量纲一致。
                score += (10 ** min(8, self.win_length - missing)) * (1 + open_ends)
        return score

    def _remote_candidates(self, board):
        """补充距离已有棋子 2--3 格、具有多方向窗口支持的交汇点。

        只用于根节点排序与扩展，不将窗口潜力解释为强制胜负。
        """
        occupied = [(r, c) for r in range(self.board_size)
                    for c in range(self.board_size) if board[r][c]]
        ranked = []
        for row, col in self._all_empty_moves(board):
            self._poll_time()
            distance = min((max(abs(row-r), abs(col-c)) for r, c in occupied),
                           default=0)
            if not 2 <= distance <= 3:
                continue
            best = 0
            for player in (self.player_id, self._other_player(self.player_id)):
                support = []
                for dr, dc in DIRECTIONS:
                    strongest = 0
                    for start in range(1-self.win_length, 1):
                        self._poll_time()
                        cells = []
                        for step in range(start, start+self.win_length):
                            r, c = row+step*dr, col+step*dc
                            if not (0 <= r < self.board_size and 0 <= c < self.board_size):
                                break
                            cells.append(board[r][c])
                        if len(cells) == self.win_length and self._other_player(player) not in cells:
                            strongest = max(strongest, cells.count(player))
                    if strongest:
                        support.append(strongest)
                if len(support) >= 2:
                    best = max(best, sum(10**count for count in support))
            if best:
                ranked.append((-best, row, col))
        ranked.sort()
        return [(r, c) for _, r, c in ranked[:2]]

    def _immediate_wins(self, board, player: int, moves: list[tuple[int, int]], max_results=None) -> list[tuple[int, int]]:
        wins = []
        for row, col in moves:
            self._poll_time()
            board[row][col] = player
            try:
                if self._is_win_from(board, row, col, player):
                    wins.append((row, col))
            finally:
                board[row][col] = EMPTY
            if max_results is not None and len(wins) >= max_results:
                break
        return wins

    def _has_vct_risk(self, board, player):
        """识别单线成熟威胁或同一空点汇合的多方向潜在威胁。"""
        opponent = self._other_player(player)
        threshold = max(2, self.win_length - 2)
        directional_support = {}
        for cells, _dr, _dc in self._line_windows:
            self._poll_time()
            values = [board[row][col] for row, col in cells]
            stones = values.count(player)
            if opponent in values or stones < 2:
                continue
            if stones >= threshold:
                return True
            # 两条不同方向的未阻断窗口在同一空点汇合时，即使每条线都还
            # 没达到 K-2，也可能在下一着同时升级。方向去重避免把同一直线
            # 上相互重叠的窗口误判为复合威胁。
            if not self.use_compound_vct_risk:
                continue
            for row, col in cells:
                if board[row][col] != EMPTY:
                    continue
                by_direction = directional_support.setdefault((row, col), {})
                direction = (_dr, _dc)
                by_direction[direction] = max(
                    stones, by_direction.get(direction, 0))
                if len(by_direction) >= 2:
                    strongest = sorted(by_direction.values(), reverse=True)
                    if strongest[0] + strongest[1] >= max(4, self.win_length - 1):
                        return True
        return False

    def _vct_attack_order(self, board, attacker, candidates):
        """优先展开能在同一点同时推进多个方向的 VCT 攻击着。"""
        defender = self._other_player(attacker)

        def priority(move):
            by_direction = {}
            for index in self._windows_by_cell[move[0]][move[1]]:
                cells, dr, dc = self._line_windows[index]
                values = [board[row][col] for row, col in cells]
                if defender in values:
                    continue
                direction = (dr, dc)
                by_direction[direction] = max(
                    values.count(attacker), by_direction.get(direction, 0))
            strongest = sorted(by_direction.values(), reverse=True)
            first = strongest[0] if strongest else 0
            second = strongest[1] if len(strongest) > 1 else 0
            return (-second, -(first + second),
                    -self._move_threat_score(
                        board, move[0], move[1], attacker),
                    move[0], move[1])

        return sorted(candidates, key=priority)

    def _affected_empty_moves(self, board, row, col):
        """新落子产生的胜点必在经过它的 K 长窗口内。"""
        result = set()
        for dr, dc in DIRECTIONS:
            for offset in range(1 - self.win_length, self.win_length):
                r, c = row + offset * dr, col + offset * dc
                if 0 <= r < self.board_size and 0 <= c < self.board_size and board[r][c] == EMPTY:
                    result.add((r, c))
        return result

    def _fork_creators(self, board, player: int, moves: list[tuple[int, int]], deadline: float | None) -> list[tuple[int, int]]:
        """找出落下后会留下至少两个一步获胜点的候选着。

        这是一层很小的威胁空间搜索。它没有代替 Alpha-Beta，只在根节点把
        明确会输的候选排除出去。
        """
        if self.use_window_graph_forks:
            wins, adjacency = self._residual_two_graph(board, player)
            creators = []
            for move in moves:
                self._check_tactical_deadline(deadline)
                if board[move[0]][move[1]] != EMPTY:
                    continue
                if len((wins - {move}) | adjacency.get(move, set())) >= 2:
                    creators.append(move)
            return creators

        creators = []
        existing = set(self._immediate_wins(
            board, player, self._possible_winning_moves(board, player)))
        for row, col in moves:
            self._check_tactical_deadline(deadline)
            if board[row][col] != EMPTY:
                continue
            board[row][col] = player
            try:
                affected = self._affected_empty_moves(board, row, col)
                affected.update(point for point in existing if board[point[0]][point[1]] == EMPTY)
                follow_up_wins = self._immediate_wins(board, player, sorted(affected), max_results=2)
                if len(follow_up_wins) >= 2:
                    creators.append((row, col))
            finally:
                board[row][col] = EMPTY
        return creators

    def _residual_two_graph(self, board, player):
        """返回已有胜点和只缺两个空点的有效窗口图。"""
        if self._threat_state is not None:
            return self._threat_state.graph(player)
        opponent = self._other_player(player)
        wins = set()
        adjacency = {}
        for cells, _dr, _dc in self._line_windows:
            self._poll_time()
            empties = []
            for row, col in cells:
                value = board[row][col]
                if value == opponent:
                    empties = None
                    break
                if value == EMPTY:
                    empties.append((row, col))
            if empties is None:
                continue
            if len(empties) == 1:
                wins.add(empties[0])
            elif len(empties) == 2:
                first, second = empties
                adjacency.setdefault(first, set()).add(second)
                adjacency.setdefault(second, set()).add(first)
        return wins, adjacency

    @staticmethod
    def _fork_defense_coverage(adjacency, move):
        """估计占据 move 后直接消失的缺两子图双威胁制造点数。"""
        removed = int(len(adjacency.get(move, ())) >= 2)
        for neighbor in adjacency.get(move, ()):
            if len(adjacency.get(neighbor, ())) == 2:
                removed += 1
        return removed

    @staticmethod
    def _defensive_candidates(
        candidates: list[tuple[int, int]], fork_creators: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """先验证已识别的威胁落点，避免短预算耗在无关发展着上。"""
        result = list(fork_creators)
        for move in candidates:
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
        """评分未阻断窗口，并识别多个方向汇聚到同一空点的空间威胁。"""
        if self._threat_state is not None:
            return self._threat_state.evaluate(self.player_id)
        score = 0
        opponent = self._other_player(self.player_id)
        own_support = {}
        opponent_support = {}
        for cells, delta_row, delta_col in self._line_windows:
            self._poll_time()
            own_count = 0
            opponent_count = 0
            for row, col in cells:
                cell = board[row][col]
                own_count += cell == self.player_id
                opponent_count += cell == opponent
            row, col = cells[0]
            if own_count and not opponent_count:
                score += self._window_utility(
                    board, row, col, delta_row, delta_col, own_count)
                if own_count >= 2:
                    for empty in cells:
                        if board[empty[0]][empty[1]] == EMPTY:
                            directions = own_support.setdefault(empty, {})
                            direction = (delta_row, delta_col)
                            directions[direction] = max(
                                directions.get(direction, 0), 10**own_count)
            elif opponent_count and not own_count:
                score -= self._window_utility(
                    board, row, col, delta_row, delta_col, opponent_count)
                if opponent_count >= 2:
                    for empty in cells:
                        if board[empty[0]][empty[1]] == EMPTY:
                            directions = opponent_support.setdefault(empty, {})
                            direction = (delta_row, delta_col)
                            directions[direction] = max(
                                directions.get(direction, 0), 10**opponent_count)
        if self.use_compound_evaluation:
            score += self._compound_support_utility(own_support)
            score -= (self._compound_support_utility(opponent_support)
                      * self.compound_defense_numerator
                      // self.compound_defense_denominator)
        return score

    @staticmethod
    def _compound_support_utility(support):
        """同一点获得至少两个方向支持时增加组合价值。"""
        value = 0
        for directions in support.values():
            if len(directions) >= 2:
                strongest = sorted(directions.values(), reverse=True)
                value += 5 * (strongest[0] + strongest[1])
        return value

    def _window_utility(self, board, row, col, delta_row, delta_col, stones):
        """未被阻断的 K 窗口效用：棋子越多、两端越开放，价值越高。"""
        before = (row - delta_row, col - delta_col)
        after = (row + self.win_length * delta_row, col + self.win_length * delta_col)
        open_ends = sum(
            0 <= r < self.board_size and 0 <= c < self.board_size and board[r][c] == EMPTY
            for r, c in (before, after)
        )
        return (10**stones) * (1 + open_ends)

    def _terminal_or_leaf(self, board, depth, last_move, last_player, player_to_move=None, deadline=None):
        if last_move is not None and self._is_win_from(board, last_move[0], last_move[1], last_player):
            return WIN_SCORE if last_player == self.player_id else -WIN_SCORE
        if not self._all_empty_moves(board):
            return 0
        if depth == 0:
            if self.extension_limit and player_to_move is not None:
                return self._forcing_leaf(board, player_to_move, deadline, self.extension_limit)
            return self._evaluate(board)
        return None

    def _forcing_leaf(self, board, player, deadline, remaining):
        """叶端最多延伸四个必须应对的落子；安静局面立即静态评分。

        先检查行棋方能否直接获胜，再判对方双胜点，避免漏掉先手反击。
        延伸无置换表，避免把不同剩余延伸深度的值混用。
        """
        self._check_deadline(deadline)
        self.extension_nodes += 1
        empties = self._all_empty_moves(board)
        if not empties:
            return 0
        if self._immediate_wins(
                board, player,
                self._possible_winning_moves(board, player)):
            return WIN_SCORE if player == self.player_id else -WIN_SCORE
        opponent = self._other_player(player)
        threats = self._immediate_wins(
            board, opponent,
            self._possible_winning_moves(board, opponent))
        if len(threats) >= 2:
            return -WIN_SCORE if player == self.player_id else WIN_SCORE
        if not threats:
            # 叶端原先在安静局面立刻静态评分，会漏掉“本手制造两个一步
            # 胜点”的强制胜法。先用连续威胁分筛出少量可疑着，再精确验证。
            if remaining and self._leaf_fork_creators(board, player, deadline):
                return WIN_SCORE if player == self.player_id else -WIN_SCORE
            # 连续冲四（VCF）：攻击方每次留下唯一的一步胜点，防守方只能
            # 封住该点；若攻击方仍可继续制造同类威胁，则它是一条独立于
            # 静态评价的强制链。深度受限且候选经威胁分筛选，适用于任意 K。
            if remaining and self._vcf_forced_win(board, player, deadline, self.vcf_limit):
                return WIN_SCORE if player == self.player_id else -WIN_SCORE
            return self._evaluate(board)
        if remaining == 0:
            return self._evaluate(board)
        row, col = threats[0]
        board[row][col] = player
        try:
            return self._forcing_leaf(board, opponent, deadline, remaining - 1)
        finally:
            board[row][col] = EMPTY

    def _leaf_fork_creators(self, board, player, deadline):
        """叶端的窄威胁空间搜索；仅精确检查可能形成开放 K-1 的着。"""
        candidates = self._ordered_candidates(board, player, self._candidate_limit())
        threshold = 2 * 10 ** (self.win_length - 1)
        suspects = [
            move for move in candidates
            if self._move_threat_score(board, move[0], move[1], player) >= threshold
        ]
        creators = []
        for row, col in suspects:
            self._check_tactical_deadline(deadline)
            board[row][col] = player
            try:
                followups = self._immediate_wins(
                    board, player, sorted(self._affected_empty_moves(board, row, col)), max_results=2
                )
                if len(followups) >= 2:
                    creators.append((row, col))
            finally:
                board[row][col] = EMPTY
        return creators

    def _vcf_forced_win(self, board, attacker, deadline, remaining):
        """受限连续冲四搜索：攻击方能否通过唯一胜点迫使连续应对。

        这是 VCF 思想的通用实现，不假定棋盘为 15×15 或胜长为 5。攻击
        着必须在落下后产生至少一个直接胜点；若产生两个胜点，立即获胜，
        若恰有一个，则守方必须封堵，搜索从该封堵后继续。守方若有自己
        的直接胜点，可先取胜，攻击链即告失败。
        """
        self._check_tactical_deadline(deadline)
        if remaining <= 0:
            return False
        defender = self._other_player(attacker)
        candidates = self._ordered_candidates(board, attacker, self._candidate_limit())
        threshold = 10 ** max(1, self.win_length - 2)
        examined = 0
        for row, col in candidates:
            self._check_tactical_deadline(deadline)
            if self._move_threat_score(board, row, col, attacker) < threshold:
                continue
            if examined >= 8:
                break
            examined += 1
            board[row][col] = attacker
            try:
                if self._is_win_from(board, row, col, attacker):
                    return True
                # 双胜点也必须服从行棋顺序：守方能立即获胜时无需封堵。
                if self._immediate_wins(
                        board, defender,
                        self._possible_winning_moves(board, defender),
                        max_results=1):
                    continue
                wins = self._immediate_wins(
                    board, attacker,
                    self._possible_winning_moves(board, attacker),
                    max_results=2)
                if len(wins) >= 2:
                    return True
                if len(wins) != 1:
                    continue
                block = wins[0]
                block_row, block_col = block
                board[block_row][block_col] = defender
                try:
                    if self._vcf_forced_win(board, attacker, deadline, remaining - 1):
                        return True
                finally:
                    board[block_row][block_col] = EMPTY
            finally:
                board[row][col] = EMPTY
        return False

    def _fork_details(self, board, player, moves, deadline):
        """返回双威胁制造点及各自对应的不同完成点。"""
        if self.use_window_graph_details:
            wins, adjacency = self._residual_two_graph(board, player)
            details = []
            for move in moves:
                self._check_tactical_deadline(deadline)
                if board[move[0]][move[1]] != EMPTY:
                    continue
                resulting_wins = (wins - {move}) | adjacency.get(move, set())
                if len(resulting_wins) >= 2:
                    details.append((move, tuple(sorted(resulting_wins)[:3])))
            return details

        details = []
        existing = set(self._immediate_wins(
            board, player, self._possible_winning_moves(board, player)))
        for move in moves:
            self._check_tactical_deadline(deadline)
            row, col = move
            if board[row][col] != EMPTY:
                continue
            board[row][col] = player
            try:
                affected = self._affected_empty_moves(board, row, col)
                affected.update(point for point in existing
                                if board[point[0]][point[1]] == EMPTY)
                wins = self._immediate_wins(
                    board, player, sorted(affected), max_results=3)
                if len(wins) >= 2:
                    details.append((move, tuple(wins)))
            finally:
                board[row][col] = EMPTY
        return details

    def _vct_defences(self, board, attacker, fork_details, deadline):
        """枚举能消除当前全部双威胁准备着的防守着。"""
        defender = self._other_player(attacker)
        relevant = []
        for creator, wins in fork_details:
            for move in (creator, *wins):
                if board[move[0]][move[1]] == EMPTY and move not in relevant:
                    relevant.append(move)
        # 防守方若能立即取胜，可以不理会攻击网络。
        for move in self._immediate_wins(
                board, defender,
                self._possible_winning_moves(board, defender)):
            if move not in relevant:
                relevant.append(move)

        defences = []
        for move in relevant:
            self._check_tactical_deadline(deadline)
            row, col = move
            board[row][col] = defender
            try:
                if self._is_win_from(board, row, col, defender):
                    defences.append(move)
                    continue
                # 一个既有双威胁只能通过占据制造点或至少一个完成点消除；
                # 因而只需重验当前依赖集合，不再为每个防守着全盘扫描。
                all_neutralized = True
                for creator, _wins in fork_details:
                    self._check_tactical_deadline(deadline)
                    if board[creator[0]][creator[1]] != EMPTY:
                        continue
                    board[creator[0]][creator[1]] = attacker
                    try:
                        wins_after = self._immediate_wins(
                            board, attacker,
                            sorted(self._affected_empty_moves(
                                board, creator[0], creator[1])),
                            max_results=2,
                        )
                    finally:
                        board[creator[0]][creator[1]] = EMPTY
                    if len(wins_after) >= 2:
                        all_neutralized = False
                        break
                if all_neutralized:
                    defences.append(move)
            finally:
                board[row][col] = EMPTY
        return defences

    def _vct_forced_win(self, board, attacker, deadline, remaining,
                        root_choice=None):
        """兼容布尔调用；只有完整证明成功才返回 True。"""
        return self._vct_status(
            board, attacker, deadline, remaining, root_choice) == VCT_WIN

    def _vct_status(self, board, attacker, deadline, remaining,
                    root_choice=None):
        """缓存不需要返回根着的 VCT 子问题。"""
        self._check_tactical_deadline(deadline)
        if root_choice is not None or not self.use_vct_transposition:
            return self._vct_status_uncached(
                board, attacker, deadline, remaining, root_choice)
        key = (attacker, remaining,
               tuple(cell for row in board for cell in row))
        cached = self._vct_table.get(key)
        if cached is not None:
            self.vct_cache_hits += 1
            return cached
        status = self._vct_status_uncached(
            board, attacker, deadline, remaining, None)
        self._vct_table[key] = status
        return status

    def _vct_status_uncached(self, board, attacker, deadline, remaining,
                             root_choice=None):
        """三值 VCT：区分完整否证与受深度限制的未知分支。"""
        self._check_tactical_deadline(deadline)
        if remaining <= 0:
            return VCT_UNKNOWN if self.use_vct_three_state else VCT_LOSS
        defender = self._other_player(attacker)
        attacker_win_moves = self._possible_winning_moves(board, attacker)
        direct = self._immediate_wins(
            board, attacker, attacker_win_moves, max_results=1)
        if direct:
            if root_choice is not None:
                root_choice.append(direct[0])
            return VCT_WIN
        defender_wins = self._immediate_wins(
            board, defender,
            self._possible_winning_moves(board, defender), max_results=2)
        if len(defender_wins) >= 2:
            return VCT_LOSS

        candidates = (defender_wins if defender_wins else
                      self._ordered_candidates(
                          board, attacker, self._tactical_candidate_limit()))
        if not defender_wins and self.use_vct_attack_order:
            candidates = self._vct_attack_order(board, attacker, candidates)
        examined = 0
        saw_unknown = False
        for move in candidates:
            self._check_tactical_deadline(deadline)
            if board[move[0]][move[1]] != EMPTY:
                continue
            # 无直接防守义务时，只检查至少具有 K-2 线路支持的攻击点。
            if not defender_wins:
                support = 0
                for index in self._windows_by_cell[move[0]][move[1]]:
                    cells, _dr, _dc = self._line_windows[index]
                    values = [board[r][c] for r, c in cells]
                    if defender not in values:
                        support = max(support, values.count(attacker) + 1)
                if support < max(2, self.win_length - 2):
                    continue
                if examined >= 12:
                    break
                examined += 1

            row, col = move
            board[row][col] = attacker
            try:
                if self._is_win_from(board, row, col, attacker):
                    if root_choice is not None:
                        root_choice.append(move)
                    return VCT_WIN
                if self._immediate_wins(
                        board, defender,
                        self._possible_winning_moves(board, defender),
                        max_results=1):
                    continue
                wins = self._immediate_wins(
                    board, attacker,
                    self._possible_winning_moves(board, attacker),
                    max_results=2)
                if len(wins) >= 2:
                    if root_choice is not None:
                        root_choice.append(move)
                    return VCT_WIN
                if len(wins) == 1:
                    block = wins[0]
                    board[block[0]][block[1]] = defender
                    try:
                        child = self._vct_status(
                            board, attacker, deadline, remaining - 1)
                        if child == VCT_WIN:
                            if root_choice is not None:
                                root_choice.append(move)
                            return VCT_WIN
                        if child == VCT_UNKNOWN:
                            saw_unknown = True
                    finally:
                        board[block[0]][block[1]] = EMPTY
                    continue

                details = self._fork_details(
                    board, attacker,
                    self._ordered_candidates(
                        board, attacker, self._tactical_candidate_limit()),
                    deadline,
                )
                if len(details) < 2:
                    continue
                defences = self._vct_defences(
                    board, attacker, details, deadline)
                if not defences:
                    if root_choice is not None:
                        root_choice.append(move)
                    return VCT_WIN
                all_refuted = True
                branch_unknown = False
                for defence in defences:
                    board[defence[0]][defence[1]] = defender
                    try:
                        child = self._vct_status(
                            board, attacker, deadline, remaining - 1)
                        if child == VCT_LOSS:
                            all_refuted = False
                            break
                        if child == VCT_UNKNOWN:
                            branch_unknown = True
                    finally:
                        board[defence[0]][defence[1]] = EMPTY
                if all_refuted and not branch_unknown:
                    if root_choice is not None:
                        root_choice.append(move)
                    return VCT_WIN
                if all_refuted and branch_unknown:
                    saw_unknown = True
            finally:
                board[row][col] = EMPTY
        return VCT_UNKNOWN if saw_unknown else VCT_LOSS

    def _forcing_win_line(self, board, attacker, remaining, deadline,
                          forced_first=None):
        """返回连续直接威胁的证明线，元素为 (行棋方, 坐标)。

        攻击方每步必须取胜、封堵对方唯一胜点，或制造至少一个直接胜点；
        防守方有自己的立即胜时可反击，攻击链失败。该函数只返回已验证的
        强制线，不以静态评价代替证明。
        """
        self._check_tactical_deadline(deadline)
        if remaining <= 0:
            return None
        defender = self._other_player(attacker)
        own_wins = self._immediate_wins(
            board, attacker, self._possible_winning_moves(board, attacker))
        if own_wins:
            return [(attacker, own_wins[0])]
        defender_wins = self._immediate_wins(
            board, defender, self._possible_winning_moves(board, defender),
            max_results=2)
        if len(defender_wins) >= 2:
            return None
        if forced_first is not None:
            candidates = [forced_first]
        elif defender_wins:
            candidates = defender_wins
        else:
            candidates = self._ordered_candidates(
                board, attacker, self._tactical_candidate_limit())
        examined = 0
        for move in candidates:
            self._check_tactical_deadline(deadline)
            if board[move[0]][move[1]] != EMPTY:
                continue
            # 没有防守义务时，只展开可能在本手后产生直接胜点的攻击点。
            if not defender_wins and forced_first is None:
                threshold = 10 ** max(1, self.win_length - 2)
                if self._move_threat_score(board, move[0], move[1],
                                           attacker) < threshold:
                    continue
                if examined >= 12:
                    break
                examined += 1
            row, col = move
            board[row][col] = attacker
            try:
                if self._is_win_from(board, row, col, attacker):
                    return [(attacker, move)]
                # 防守方可立即取胜时不会服从攻击方的威胁。
                if self._immediate_wins(
                                        board, defender,
                                        self._possible_winning_moves(board, defender),
                                        max_results=1):
                    continue
                threats = self._immediate_wins(
                    board, attacker,
                    self._possible_winning_moves(board, attacker),
                    max_results=2)
                if len(threats) >= 2 and remaining >= 2:
                    return [(attacker, move), (defender, threats[0]),
                            (attacker, threats[1])]
                if len(threats) != 1 or remaining < 2:
                    continue
                block = threats[0]
                board[block[0]][block[1]] = defender
                try:
                    tail = self._forcing_win_line(
                        board, attacker, remaining - 1, deadline)
                finally:
                    board[block[0]][block[1]] = EMPTY
                if tail:
                    return [(attacker, move), (defender, block)] + tail
            finally:
                board[row][col] = EMPTY
        return None

    def _shortest_forcing_line(self, board, attacker, maximum, deadline,
                               forced_first=None):
        """以攻击方落子数迭代加深，返回预算内最短的强制胜证明。"""
        for attacker_moves in range(1, maximum + 1):
            self._check_tactical_deadline(deadline)
            line = self._forcing_win_line(
                board, attacker, attacker_moves, deadline,
                forced_first=forced_first)
            if line:
                return line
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
        terminal = self._terminal_or_leaf(board, depth, last_move, last_player, player_to_move, deadline)
        if terminal is not None:
            return terminal
        local_limit = candidate_limit
        if (self.use_progressive_width and candidate_limit is not None
                and ply > 0):
            local_limit = max(6, candidate_limit - 2 * min(ply, 3))
        moves = self._ordered_candidates(board, player_to_move, local_limit)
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

    def _alphabeta_value(self, board, depth, player_to_move, last_move, last_player, alpha, beta, deadline=None, candidate_limit=None, ply=0):
        """与普通 MiniMax 使用同一候选与评估，只多出 alpha/beta 边界。"""
        self._check_deadline(deadline)
        terminal = self._terminal_or_leaf(board, depth, last_move, last_player, player_to_move, deadline)
        if terminal is not None:
            return terminal
        key, transform = self._canonical_state_key(board, player_to_move)
        cached = self._transposition_table.get(key)
        tt_move = (
            self._transform_move(cached[3], self.board_size, self._inverse_transform(transform))
            if cached is not None and cached[3] is not None else None
        )
        if cached is not None and cached[0] >= depth:
            self.tt_hits += 1
            _, value, bound, _ = cached
            if bound == "EXACT":
                return value
            if bound == "LOWER":
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value
        original_alpha, original_beta = alpha, beta
        moves = self._ordered_candidates(board, player_to_move, candidate_limit)
        moves = self._prioritize_tt_move(moves, tt_move)
        if self.use_killer_order:
            killers = self._killer_moves.get(ply, ())
            moves = [m for m in killers if m in moves] + [
                m for m in moves if m not in killers]
        if player_to_move == self.player_id:
            value = -WIN_SCORE
            best_move = moves[0]
            for index, (row, col) in enumerate(moves):
                board[row][col] = player_to_move
                try:
                    if self.use_pvs and index:
                        score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, min(beta, alpha + 1), deadline, candidate_limit, ply + 1)
                        if alpha < score < beta:
                            self.pvs_researches += 1
                            score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit, ply + 1)
                    else:
                        score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit, ply + 1)
                finally:
                    board[row][col] = EMPTY
                if score > value:
                    value, best_move = score, (row, col)
                alpha = max(alpha, value)
                if alpha >= beta:
                    self._record_killer(ply, (row, col))
                    break
            bound = "UPPER" if value <= original_alpha else "LOWER" if value >= original_beta else "EXACT"
            self._store_tt(key, depth, value, bound, self._transform_move(best_move, self.board_size, transform))
            return value
        value = WIN_SCORE
        best_move = moves[0]
        for index, (row, col) in enumerate(moves):
            board[row][col] = player_to_move
            try:
                if self.use_pvs and index:
                    score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, max(alpha, beta - 1), beta, deadline, candidate_limit, ply + 1)
                    if alpha < score < beta:
                        self.pvs_researches += 1
                        score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit, ply + 1)
                else:
                    score = self._alphabeta_value(board, depth - 1, self._other_player(player_to_move), (row, col), player_to_move, alpha, beta, deadline, candidate_limit, ply + 1)
            finally:
                board[row][col] = EMPTY
            if score < value:
                value, best_move = score, (row, col)
            beta = min(beta, value)
            if alpha >= beta:
                self._record_killer(ply, (row, col))
                break
        bound = "UPPER" if value <= original_alpha else "LOWER" if value >= original_beta else "EXACT"
        self._store_tt(key, depth, value, bound, self._transform_move(best_move, self.board_size, transform))
        return value

    def _record_killer(self, ply, move):
        """每层保留两个最近造成截断的合法着，仅影响排序。"""
        if not self.use_killer_order:
            return
        moves = list(self._killer_moves.get(ply, ()))
        if move in moves:
            moves.remove(move)
        moves.insert(0, move)
        self._killer_moves[ply] = tuple(moves[:2])

    @staticmethod
    def _transform_move(move, size, transform):
        """将坐标映射到八个方形棋盘对称之一。"""
        row, col = move
        last = size - 1
        if transform == 0:
            return row, col
        if transform == 1:
            return col, last - row
        if transform == 2:
            return last - row, last - col
        if transform == 3:
            return last - col, row
        if transform == 4:
            return row, last - col
        if transform == 5:
            return last - row, col
        if transform == 6:
            return col, row
        return last - col, last - row

    @staticmethod
    def _inverse_transform(transform):
        return (0, 3, 2, 1, 4, 5, 6, 7)[transform]

    def _canonical_state_key(self, board, player_to_move):
        """返回八种旋转/镜像表示中字典序最小的置换表键及其变换。"""
        if not self.use_symmetric_tt:
            return (tuple(cell for row in board for cell in row), player_to_move), 0
        size = self.board_size
        representations = []
        for transform in range(8):
            cells = [EMPTY] * (size * size)
            for row in range(size):
                for col in range(size):
                    target_row, target_col = self._transform_move((row, col), size, transform)
                    cells[target_row * size + target_col] = board[row][col]
            representations.append(tuple(cells))
        canonical = min(range(8), key=lambda index: representations[index])
        return (representations[canonical], player_to_move), canonical

    @staticmethod
    def _prioritize_tt_move(moves, tt_move):
        """缓存着法仍合法时移到首位；否则保持启发式原有顺序。"""
        if tt_move in moves:
            return [tt_move] + [move for move in moves if move != tt_move]
        return moves

    def _store_tt(self, key, depth, value, bound, best_move):
        if len(self._transposition_table) < 100_000:
            self._transposition_table[key] = (depth, value, bound, best_move)
