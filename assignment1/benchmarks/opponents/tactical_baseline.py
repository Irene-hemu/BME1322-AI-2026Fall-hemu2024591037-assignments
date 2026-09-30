"""公开、可解释的 A2 战术基线。

顺序：立即取胜 > 阻止对手一步取胜 > 靠近中心。
"""

NAME = "tactical-baseline-a2"
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _in_bounds(board, row, col):
    return 0 <= row < len(board) and 0 <= col < len(board)


def _is_winning_move(board, row, col, player, win_length):
    if not _in_bounds(board, row, col) or board[row][col] != EMPTY:
        return False
    board[row][col] = player
    try:
        for delta_row, delta_col in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                check_row, check_col = row + sign * delta_row, col + sign * delta_col
                while _in_bounds(board, check_row, check_col) and board[check_row][check_col] == player:
                    count += 1
                    check_row += sign * delta_row
                    check_col += sign * delta_col
            if count >= win_length:
                return True
        return False
    finally:
        board[row][col] = EMPTY


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def get_move(self, board, last_opponent_move, time_limit):
        empties = [
            (row, col)
            for row in range(self.board_size)
            for col in range(self.board_size)
            if board[row][col] == EMPTY
        ]
        if not empties:
            raise ValueError("没有合法落子")
        opponent = WHITE if self.player_id == BLACK else BLACK
        for move in empties:
            if _is_winning_move(board, *move, self.player_id, self.win_length):
                return move
        for move in empties:
            if _is_winning_move(board, *move, opponent, self.win_length):
                return move
        middle = (self.board_size - 1) / 2
        return min(empties, key=lambda move: (abs(move[0] - middle) + abs(move[1] - middle), move))
