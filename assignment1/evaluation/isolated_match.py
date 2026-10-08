"""Windows 也可强制回收超时 AI 调用的协议对局器。"""

from __future__ import annotations

import copy
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

from ai_loader import load_ai
from benchmarks.match_runner import _build_record, _valid_protocol_move
from gomoku_game import BLACK, WHITE, GomokuGame, validate_configuration


def _worker(path: str, player: int, board_size: int, win_length: int, connection) -> None:
    """每名 AI 每局一个子进程，保留其实例状态，父进程负责硬超时。"""
    try:
        ai_class, _ = load_ai(path)
        ai = ai_class(player, board_size, win_length)
        connection.send(("ready", None))
        while True:
            message = connection.recv()
            if message is None:
                return
            board, last_move, time_limit = message
            try:
                connection.send(("move", ai.get_move(board, last_move, time_limit)))
            except BaseException as exc:
                connection.send(("error", repr(exc)))
    except BaseException as exc:
        try:
            connection.send(("boot_error", repr(exc)))
        except BaseException:
            pass


class _Actor:
    def __init__(self, path: Path, player: int, board_size: int, win_length: int) -> None:
        parent, child = mp.get_context("spawn").Pipe()
        self.connection = parent
        self.process = mp.get_context("spawn").Process(target=_worker, args=(str(path), player, board_size, win_length, child))
        self.process.start()
        child.close()
        if not self.connection.poll(5.0):
            self.stop()
            raise RuntimeError(f"AI 初始化超时：{path}")
        kind, value = self.connection.recv()
        if kind != "ready":
            self.stop()
            raise RuntimeError(f"AI 初始化失败：{value}")

    def move(self, board: list[list[int]], last_move: tuple[int, int] | None, time_limit: float) -> tuple[Any, str | None, float]:
        start = time.perf_counter()
        try:
            self.connection.send((board, last_move, time_limit))
            if not self.connection.poll(time_limit):
                self.stop()
                return None, "timeout", time.perf_counter() - start
            kind, value = self.connection.recv()
            return (value, None, time.perf_counter() - start) if kind == "move" else (None, f"exception: {value}", time.perf_counter() - start)
        except (BrokenPipeError, EOFError, OSError) as exc:
            return None, f"worker_error: {exc!r}", time.perf_counter() - start

    def stop(self) -> None:
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(1.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.connection.close()


def play_one_game_isolated(
    black_path: Path, white_path: Path, *, board_size: int, win_length: int, time_limit: float,
    black_id: str, white_id: str, opening_moves: list[tuple[int, int]] | None = None,
    black_time_limit: float | None = None, white_time_limit: float | None = None,
) -> dict[str, Any]:
    """与基础记录格式一致，但违规或超时 AI 会被子进程强制终止。"""
    validate_configuration(board_size, win_length)
    game = GomokuGame(board_size, win_length)
    ids = {BLACK: black_id, WHITE: white_id}
    paths = {BLACK: black_path, WHITE: white_path}
    limits = {BLACK: black_time_limit or time_limit, WHITE: white_time_limit or time_limit}
    last_moves: dict[int, tuple[int, int] | None] = {BLACK: None, WHITE: None}
    elapsed = {BLACK: 0.0, WHITE: 0.0}
    events: list[dict[str, Any]] = []
    for ply, move in enumerate(opening_moves or [], 1):
        row, col = move
        player = game.current_player
        if not game.is_legal_move(row, col):
            raise ValueError(f"开局第 {ply} 手非法: {move}")
        game.play_move(row, col)
        last_moves[player] = move
        events.append({"ply": ply, "player": player, "player_id": "opening-book", "move": list(move), "opening": True})
        if game.is_finished:
            raise ValueError("开局不能已经结束")
    actors: dict[int, _Actor] = {}
    try:
        actors = {player: _Actor(paths[player], player, board_size, win_length) for player in (BLACK, WHITE)}
        while not game.is_finished:
            player, opponent = game.current_player, (WHITE if game.current_player == BLACK else BLACK)
            board = game.board_copy()
            before = copy.deepcopy(board)
            proposed, error, seconds = actors[player].move(board, last_moves[opponent], limits[player])
            elapsed[player] += seconds
            event: dict[str, Any] = {"ply": game.move_count + 1, "player": player, "player_id": ids[player], "last_opponent_move": list(last_moves[opponent]) if last_moves[opponent] else None, "proposed_move": list(proposed) if isinstance(proposed, (tuple, list)) else proposed, "elapsed_seconds": seconds, "time_limit_seconds": limits[player]}
            move = _valid_protocol_move(proposed, game)
            if board != before:
                reason = "input_board_modified"
            elif error:
                reason = error
            elif move is None:
                reason = "illegal_move"
            else:
                game.play_move(*move)
                last_moves[player] = move
                event["move"] = list(move)
                events.append(event)
                continue
            event["error"] = reason
            events.append(event)
            return _build_record(game, events, ids, opponent, reason, elapsed)
        reason = f"{win_length}-in-a-row" if game.winner else "board_full"
        return _build_record(game, events, ids, game.winner, reason, elapsed)
    finally:
        for actor in actors.values():
            actor.stop()
