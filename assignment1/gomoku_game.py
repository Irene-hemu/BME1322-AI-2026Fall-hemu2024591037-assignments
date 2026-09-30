"""广义五子棋的规则引擎。

本模块只负责规则和棋局状态，不包含任何 AI 决策。保持这一边界能让
后续的搜索、命令行界面和测试共用同一套落子与胜负规则。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

EMPTY: Final[int] = 0
BLACK: Final[int] = 1
WHITE: Final[int] = 2
DIRECTIONS: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),   # 横向
    (1, 0),   # 纵向
    (1, 1),   # 主对角线
    (1, -1),  # 副对角线
)


class GomokuError(Exception):
    """五子棋引擎的基础异常。"""


class InvalidMoveError(GomokuError):
    """落子坐标或目标格不合法。"""


class GameFinishedError(GomokuError):
    """对已经结束的棋局继续落子。"""


def validate_configuration(board_size: int, win_length: int) -> None:
    """检查通用 N、K 配置。

    题目评测主要使用 5 <= N <= 15、3 <= K <= N。本规则模块保留
    N=3、4 的支持，便于小棋盘单元测试；生产入口会按作业范围限制参数。
    """
    if isinstance(board_size, bool) or not isinstance(board_size, int):
        raise ValueError("board_size 必须是整数")
    if isinstance(win_length, bool) or not isinstance(win_length, int):
        raise ValueError("win_length 必须是整数")
    if board_size < 3:
        raise ValueError("board_size 必须至少为 3")
    if not 3 <= win_length <= board_size:
        raise ValueError("必须满足 3 <= win_length <= board_size")


@dataclass
class GomokuGame:
    """一个从空棋盘开始的广义五子棋局。"""

    board_size: int = 15
    win_length: int = 5
    board: list[list[int]] = field(init=False)
    current_player: int = field(default=BLACK, init=False)
    winner: int = field(default=EMPTY, init=False)
    move_count: int = field(default=0, init=False)
    last_move: tuple[int, int] | None = field(default=None, init=False)
    winning_line: list[tuple[int, int]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        validate_configuration(self.board_size, self.win_length)
        self.board = [[EMPTY for _ in range(self.board_size)] for _ in range(self.board_size)]

    @property
    def is_draw(self) -> bool:
        """棋盘填满且尚未出现胜者时为和棋。"""
        return self.winner == EMPTY and self.move_count == self.board_size**2

    @property
    def is_finished(self) -> bool:
        return self.winner != EMPTY or self.is_draw

    def is_in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.board_size and 0 <= col < self.board_size

    def is_legal_move(self, row: int, col: int) -> bool:
        """只检查坐标和空位，不改变棋盘。"""
        return (
            not isinstance(row, bool)
            and not isinstance(col, bool)
            and isinstance(row, int)
            and isinstance(col, int)
            and self.is_in_bounds(row, col)
            and self.board[row][col] == EMPTY
        )

    def legal_moves(self) -> list[tuple[int, int]]:
        """按行优先顺序给出所有合法落子。"""
        if self.is_finished:
            return []
        return [
            (row, col)
            for row in range(self.board_size)
            for col in range(self.board_size)
            if self.board[row][col] == EMPTY
        ]

    def play_move(self, row: int, col: int) -> None:
        """由当前行棋方落一子，并更新胜负、回合和最近落子。"""
        if self.is_finished:
            raise GameFinishedError("棋局已经结束，不能继续落子")
        if not self.is_legal_move(row, col):
            raise InvalidMoveError(f"非法落子: ({row!r}, {col!r})")

        player = self.current_player
        self.board[row][col] = player
        self.move_count += 1
        self.last_move = (row, col)

        # 先判胜，再判棋盘填满，避免最后一子连成 K 子时被误判为和棋。
        winning_line = self.winning_line_from(row, col, player)
        if winning_line:
            self.winner = player
            self.winning_line = winning_line
        elif self.move_count < self.board_size**2:
            self.current_player = WHITE if player == BLACK else BLACK

    def check_win_from(self, row: int, col: int, player: int | None = None) -> bool:
        """检查经过 (row, col) 的四个方向是否有至少 K 个同色棋子。"""
        return bool(self.winning_line_from(row, col, player))

    def winning_line_from(self, row: int, col: int, player: int | None = None) -> list[tuple[int, int]]:
        """返回经过落子的获胜连线；未获胜时返回空列表。"""
        if not self.is_in_bounds(row, col):
            return []
        expected_player = self.board[row][col] if player is None else player
        if expected_player not in (BLACK, WHITE) or self.board[row][col] != expected_player:
            return []

        for delta_row, delta_col in DIRECTIONS:
            before = self._line_on_one_side(row, col, -delta_row, -delta_col, expected_player)
            after = self._line_on_one_side(row, col, delta_row, delta_col, expected_player)
            line = list(reversed(before)) + [(row, col)] + after
            if len(line) >= self.win_length:
                return line
        return []

    def _line_on_one_side(self, row: int, col: int, delta_row: int, delta_col: int, player: int) -> list[tuple[int, int]]:
        line = []
        row += delta_row
        col += delta_col
        while self.is_in_bounds(row, col) and self.board[row][col] == player:
            line.append((row, col))
            row += delta_row
            col += delta_col
        return line

    def _count_one_side(self, row: int, col: int, delta_row: int, delta_col: int, player: int) -> int:
        return len(self._line_on_one_side(row, col, delta_row, delta_col, player))

    def board_copy(self) -> list[list[int]]:
        """返回棋盘深拷贝，供界面、记录器和后续 AI 安全读取。"""
        return [row[:] for row in self.board]
