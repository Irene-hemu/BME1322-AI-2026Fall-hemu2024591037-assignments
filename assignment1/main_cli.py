"""广义五子棋命令行界面：人人、人机、机机三种模式。"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Callable

from ai_loader import load_ai
from gomoku_game import BLACK, EMPTY, WHITE, GomokuGame, InvalidMoveError

STONE = {EMPTY: ".", BLACK: "X", WHITE: "O"}
PROJECT_DIR = Path(__file__).resolve().parent


class UserQuit(Exception):
    """用户主动结束命令行对局。"""


def format_board(board: list[list[int]]) -> str:
    """以带行列编号的文本显示棋盘。"""
    board_size = len(board)
    header = "    " + " ".join(f"{column:>2}" for column in range(board_size))
    rows = [header]
    for row_index, row in enumerate(board):
        rows.append(f"{row_index:>3} " + " ".join(f"{STONE[cell]:>2}" for cell in row))
    return "\n".join(rows)


def validate_cli_config(board_size: int, win_length: int, time_limit: float) -> None:
    """命令行按题目主要配置范围检查参数。"""
    if not 5 <= board_size <= 15:
        raise ValueError("作业 CLI 要求 5 <= --board <= 15")
    if not 3 <= win_length <= board_size:
        raise ValueError("必须满足 3 <= --win <= --board")
    if time_limit <= 0:
        raise ValueError("--time 必须大于 0")


def parse_human_move(raw: str) -> tuple[int, int]:
    """解析形如 `3 7` 的人类输入。"""
    parts = raw.strip().replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("请输入两个整数，例如：3 7")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError("坐标必须是整数，例如：3 7") from exc


def _player_name(player: int) -> str:
    return "黑棋 X" if player == BLACK else "白棋 O"


def _output_board(game: GomokuGame, output_fn: Callable[[str], None], quiet: bool) -> None:
    if not quiet:
        output_fn(format_board(game.board))


def _finish_message(game: GomokuGame, output_fn: Callable[[str], None]) -> None:
    if game.winner != EMPTY:
        output_fn(f"游戏结束：{_player_name(game.winner)} 获胜，共 {game.move_count} 手。")
    elif game.is_draw:
        output_fn(f"游戏结束：和棋，共 {game.move_count} 手。")


def _human_turn(game: GomokuGame, input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> tuple[int, int]:
    while True:
        raw = input_fn(f"{_player_name(game.current_player)} 落子，输入“行 列”，输入 q 退出：")
        if raw.strip().lower() in {"q", "quit", "exit"}:
            raise UserQuit
        try:
            move = parse_human_move(raw)
            game.play_move(*move)
            return move
        except (ValueError, InvalidMoveError) as exc:
            output_fn(f"输入无效：{exc}")


def _ai_turn(game: GomokuGame, ai, ai_name: str, last_opponent_move, time_limit: float, output_fn: Callable[[str], None]) -> tuple[int, int]:
    board_for_ai = game.board_copy()
    before_call = copy.deepcopy(board_for_ai)
    start = time.perf_counter()
    move = ai.get_move(board_for_ai, last_opponent_move, time_limit)
    elapsed = time.perf_counter() - start
    if board_for_ai != before_call:
        raise RuntimeError(f"{ai_name} 修改了裁判传入棋盘")
    if elapsed > time_limit:
        raise RuntimeError(f"{ai_name} 超时：{elapsed:.3f}s > {time_limit:.3f}s")
    if not isinstance(move, tuple) or len(move) != 2 or any(type(value) is not int for value in move):
        raise RuntimeError(f"{ai_name} 返回的坐标类型不符合协议：{move!r}")
    try:
        game.play_move(*move)
    except InvalidMoveError as exc:
        raise RuntimeError(f"{ai_name} 返回非法落子 {move!r}") from exc
    output_fn(f"{_player_name(WHITE if game.current_player == BLACK else BLACK)} {ai_name} -> {move}（{elapsed:.3f}s）")
    return move


def play_human_vs_human(
    board_size: int,
    win_length: int,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    quiet: bool = False,
) -> GomokuGame:
    game = GomokuGame(board_size, win_length)
    _output_board(game, output_fn, quiet)
    try:
        while not game.is_finished:
            _human_turn(game, input_fn, output_fn)
            _output_board(game, output_fn, quiet)
    except UserQuit:
        output_fn("已退出本局，棋局未计入结果。")
        return game
    _finish_message(game, output_fn)
    return game


def play_human_vs_ai(
    board_size: int,
    win_length: int,
    ai_class: type,
    ai_name: str,
    human_player: int,
    time_limit: float,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    quiet: bool = False,
) -> GomokuGame:
    game = GomokuGame(board_size, win_length)
    ai_player = WHITE if human_player == BLACK else BLACK
    ai = ai_class(ai_player, board_size, win_length)
    last_moves = {BLACK: None, WHITE: None}
    _output_board(game, output_fn, quiet)
    try:
        while not game.is_finished:
            current_player = game.current_player
            if current_player == human_player:
                last_moves[current_player] = _human_turn(game, input_fn, output_fn)
            else:
                opponent = WHITE if current_player == BLACK else BLACK
                last_moves[current_player] = _ai_turn(game, ai, ai_name, last_moves[opponent], time_limit, output_fn)
            _output_board(game, output_fn, quiet)
    except UserQuit:
        output_fn("已退出本局，棋局未计入结果。")
        return game
    _finish_message(game, output_fn)
    return game


def play_ai_vs_ai(
    board_size: int,
    win_length: int,
    black_class: type,
    black_name: str,
    white_class: type,
    white_name: str,
    time_limit: float,
    *,
    output_fn: Callable[[str], None] = print,
    quiet: bool = False,
) -> GomokuGame:
    game = GomokuGame(board_size, win_length)
    instances = {BLACK: black_class(BLACK, board_size, win_length), WHITE: white_class(WHITE, board_size, win_length)}
    names = {BLACK: black_name, WHITE: white_name}
    last_moves = {BLACK: None, WHITE: None}
    _output_board(game, output_fn, quiet)
    while not game.is_finished:
        player = game.current_player
        opponent = WHITE if player == BLACK else BLACK
        last_moves[player] = _ai_turn(game, instances[player], names[player], last_moves[opponent], time_limit, output_fn)
        _output_board(game, output_fn, quiet)
    _finish_message(game, output_fn)
    return game


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 1：广义五子棋 CLI")
    parser.add_argument("--mode", choices=("pvp", "pva", "ava"), default="pva", help="pvp=人人，pva=人机，ava=机机")
    parser.add_argument("--board", type=int, default=15, help="棋盘边长 N，作业 CLI 范围为 5–15")
    parser.add_argument("--win", type=int, default=5, help="连珠数 K")
    parser.add_argument("--time", type=float, default=5.0, help="每步 AI 时限，单位秒")
    parser.add_argument("--human-player", type=int, choices=(1, 2), default=1, help="人机模式中人类棋色，1=黑，2=白")
    parser.add_argument("--ai", type=Path, default=PROJECT_DIR / "gomoku_ai.py", help="人机模式使用的 AI 文件")
    parser.add_argument("--black-ai", type=Path, default=PROJECT_DIR / "gomoku_ai.py", help="机机模式黑棋 AI 文件")
    parser.add_argument("--white-ai", type=Path, default=PROJECT_DIR / "random_ai.py", help="机机模式白棋 AI 文件")
    parser.add_argument("--quiet", action="store_true", help="不逐步显示棋盘")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_cli_config(args.board, args.win, args.time)
        if args.mode == "pvp":
            play_human_vs_human(args.board, args.win, quiet=args.quiet)
        elif args.mode == "pva":
            ai_class, ai_name = load_ai(args.ai)
            play_human_vs_ai(args.board, args.win, ai_class, ai_name, args.human_player, args.time, quiet=args.quiet)
        else:
            black_class, black_name = load_ai(args.black_ai)
            white_class, white_name = load_ai(args.white_ai)
            play_ai_vs_ai(args.board, args.win, black_class, black_name, white_class, white_name, args.time, quiet=args.quiet)
    except (ValueError, FileNotFoundError, ImportError, AttributeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
