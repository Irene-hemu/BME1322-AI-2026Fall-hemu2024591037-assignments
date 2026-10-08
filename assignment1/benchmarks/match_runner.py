"""A2 的最小协议对局、结构化记录和重放工具。"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from ai_loader import load_ai
from gomoku_game import BLACK, EMPTY, WHITE, GomokuGame, InvalidMoveError, validate_configuration


def _valid_protocol_move(move: Any, game: GomokuGame) -> tuple[int, int] | None:
    """镜像课程裁判的基本返回值检查，合法时返回不可变元组。"""
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return None
    row, col = move
    if isinstance(row, bool) or isinstance(col, bool) or not isinstance(row, int) or not isinstance(col, int):
        return None
    return (row, col) if game.is_legal_move(row, col) else None


def _build_record(game, events, player_ids, winner, reason, elapsed_by_player):
    return {
        "schema_version": 1,
        "config": {"board_size": game.board_size, "win_length": game.win_length},
        "players": {"black": player_ids[BLACK], "white": player_ids[WHITE]},
        "events": events,
        "result": {
            "winner": winner,
            "reason": reason,
            "moves": game.move_count,
            "elapsed_seconds_by_player": {"black": elapsed_by_player[BLACK], "white": elapsed_by_player[WHITE]},
        },
        "final_board": game.board_copy(),
    }


def play_one_game(
    black_class: type,
    white_class: type,
    *,
    board_size: int,
    win_length: int,
    time_limit: float,
    black_id: str,
    white_id: str,
    opening_moves: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """运行一局并返回可 JSON 序列化的完整记录。

    A2 的目标是记录与回放，超时通过返回后的耗时标记。对未知或可能卡死的
    第三方 AI，仍应使用教师 arena.py 的线程看门狗做正式兼容性检查。
    """
    validate_configuration(board_size, win_length)
    if time_limit <= 0:
        raise ValueError("time_limit 必须大于 0")
    game = GomokuGame(board_size, win_length)
    instances = {BLACK: black_class(BLACK, board_size, win_length), WHITE: white_class(WHITE, board_size, win_length)}
    player_ids = {BLACK: black_id, WHITE: white_id}
    last_moves: dict[int, tuple[int, int] | None] = {BLACK: None, WHITE: None}
    elapsed_by_player = {BLACK: 0.0, WHITE: 0.0}
    events: list[dict[str, Any]] = []

    # 开局只由评测配置提供。它在交换候选 AI 的黑白身份时保持原棋子颜色，
    # 因而两局从完全相同的局面、相同的行棋方继续。
    for opening_ply, move in enumerate(opening_moves or [], start=1):
        if not isinstance(move, (tuple, list)) or len(move) != 2:
            raise ValueError(f"开局第 {opening_ply} 手格式错误")
        row, col = move
        player = game.current_player
        if not game.is_legal_move(row, col):
            raise ValueError(f"开局第 {opening_ply} 手非法: {move}")
        game.play_move(row, col)
        last_moves[player] = (row, col)
        events.append({"ply": opening_ply, "player": player, "player_id": "opening-book", "move": [row, col], "opening": True})
        if game.is_finished:
            raise ValueError("开局不能已经结束")

    while not game.is_finished:
        player = game.current_player
        opponent = WHITE if player == BLACK else BLACK
        board_for_ai = game.board_copy()
        board_before_call = copy.deepcopy(board_for_ai)
        start = time.perf_counter()
        try:
            proposed_move = instances[player].get_move(board_for_ai, last_moves[opponent], time_limit)
            call_error = None
        except BaseException as exc:
            proposed_move = None
            call_error = f"exception: {exc!r}"
        elapsed = time.perf_counter() - start
        elapsed_by_player[player] += elapsed
        move = _valid_protocol_move(proposed_move, game)
        event: dict[str, Any] = {
            "ply": game.move_count + 1,
            "player": player,
            "player_id": player_ids[player],
            "last_opponent_move": list(last_moves[opponent]) if last_moves[opponent] else None,
            "proposed_move": list(proposed_move) if isinstance(proposed_move, (tuple, list)) else proposed_move,
            "elapsed_seconds": elapsed,
        }
        if board_for_ai != board_before_call:
            reason = "input_board_modified"
        elif call_error:
            reason = call_error
        elif elapsed > time_limit:
            reason = "timeout"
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
        winner = opponent
        return _build_record(game, events, player_ids, winner, reason, elapsed_by_player)

    reason = f"{win_length}-in-a-row" if game.winner != EMPTY else "board_full"
    return _build_record(game, events, player_ids, game.winner, reason, elapsed_by_player)


def replay_record(record: dict[str, Any]) -> GomokuGame:
    """按记录逐步复放，发现记录非法或结果不一致时抛出 ValueError。"""
    config = record["config"]
    game = GomokuGame(config["board_size"], config["win_length"])
    for event in record["events"]:
        if "move" not in event:
            break
        if event["player"] != game.current_player:
            raise ValueError(f"ply {event['ply']} 的行棋方与复放棋局不一致")
        try:
            game.play_move(*event["move"])
        except InvalidMoveError as exc:
            raise ValueError(f"ply {event['ply']} 不是合法落子") from exc
    result = record["result"]
    if game.move_count != result["moves"] or game.winner != result["winner"]:
        raise ValueError("复放结果与保存记录不一致")
    if game.board != record["final_board"]:
        raise ValueError("复放棋盘与保存棋盘不一致")
    return game


def play_match(
    ai_path_a: str | Path,
    ai_path_b: str | Path,
    *,
    board_size: int = 15,
    win_length: int = 5,
    time_limit: float = 5.0,
    games: int = 2,
    opening_moves: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """加载两份协议 AI，连续比赛并在偶数局交换先后手。"""
    if games < 1:
        raise ValueError("games 必须至少为 1")
    class_a, name_a = load_ai(ai_path_a)
    class_b, name_b = load_ai(ai_path_b)
    records = []
    for game_number in range(games):
        if game_number % 2 == 0:
            black_class, white_class, black_id, white_id = class_a, class_b, name_a, name_b
        else:
            black_class, white_class, black_id, white_id = class_b, class_a, name_b, name_a
        record = play_one_game(
            black_class,
            white_class,
            board_size=board_size,
            win_length=win_length,
            time_limit=time_limit,
            black_id=black_id,
            white_id=white_id,
            opening_moves=opening_moves,
        )
        record["game_number"] = game_number + 1
        records.append(record)
    return records
