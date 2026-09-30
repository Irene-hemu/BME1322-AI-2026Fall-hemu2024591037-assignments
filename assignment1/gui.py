"""广义五子棋 Tkinter 图形界面，用于人机对弈和调试观察。"""

from __future__ import annotations

import copy
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ai_loader import load_ai
from gomoku_game import BLACK, EMPTY, WHITE, GomokuGame, InvalidMoveError

PROJECT_DIR = Path(__file__).resolve().parent
# 15×15 常规棋盘下仍保持约 66 像素的格距，便于人机对弈与复盘。
CANVAS_SIZE = 1_060
GRID_MARGIN = 70


def validate_gui_config(board_size: int, win_length: int, time_limit: float) -> None:
    if not 5 <= board_size <= 15:
        raise ValueError("棋盘边长 N 必须在 5 到 15 之间")
    if not 3 <= win_length <= board_size:
        raise ValueError("必须满足 3 ≤ K ≤ N")
    if time_limit <= 0:
        raise ValueError("每步时限必须大于 0")


class GomokuGui(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("BME1322 Assignment 1 · 广义五子棋")
        self.geometry("1540x1200")
        self.minsize(1460, 1120)

        # 常规五子棋：15×15 棋盘，先形成五连者获胜。
        self.board_size_var = tk.IntVar(value=15)
        self.win_length_var = tk.IntVar(value=5)
        self.time_limit_var = tk.DoubleVar(value=1.0)
        self.mode_var = tk.StringVar(value="人机对战")
        self.human_player_var = tk.StringVar(value="黑棋 X")
        self.black_ai_path_var = tk.StringVar(value=str(PROJECT_DIR / "gomoku_ai.py"))
        self.white_ai_path_var = tk.StringVar(value=str(PROJECT_DIR / "random_ai.py"))
        self.status_var = tk.StringVar(value="请设置模式和参数，然后点击“新开一局”。")
        self.debug_var = tk.StringVar(value="调试信息将在 AI 落子后显示。")

        self.game: GomokuGame | None = None
        self.instances: dict[int, object] = {}
        self.ai_names: dict[int, str] = {}
        self.last_moves: dict[int, tuple[int, int] | None] = {BLACK: None, WHITE: None}
        self.autoplay = False
        self._after_id: str | None = None

        self._build_layout()
        self._on_mode_change()

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=0)
        root.rowconfigure(1, weight=1)

        controls = ttk.LabelFrame(root, text="对局设置", padding=8)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        for column in range(8):
            controls.columnconfigure(column, weight=1 if column in (5, 7) else 0)

        ttk.Label(controls, text="模式").grid(row=0, column=0, sticky="w")
        self.mode_box = ttk.Combobox(controls, textvariable=self.mode_var, values=("人人对战", "人机对战", "机机对战"), state="readonly", width=10)
        self.mode_box.grid(row=0, column=1, padx=(4, 12))
        self.mode_box.bind("<<ComboboxSelected>>", lambda _event: self._on_mode_change())
        ttk.Label(controls, text="N").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(controls, from_=5, to=15, textvariable=self.board_size_var, width=5).grid(row=0, column=3, padx=(4, 10))
        ttk.Label(controls, text="K").grid(row=0, column=4, sticky="w")
        ttk.Spinbox(controls, from_=3, to=15, textvariable=self.win_length_var, width=5).grid(row=0, column=5, sticky="w", padx=(4, 10))
        ttk.Label(controls, text="每步秒数").grid(row=0, column=6, sticky="w")
        ttk.Spinbox(controls, from_=0.05, to=10.0, increment=0.05, textvariable=self.time_limit_var, width=6).grid(row=0, column=7, sticky="w", padx=(4, 10))

        ttk.Label(controls, text="人类棋色").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.human_box = ttk.Combobox(controls, textvariable=self.human_player_var, values=("黑棋 X", "白棋 O"), state="readonly", width=10)
        self.human_box.grid(row=1, column=1, padx=(4, 12), pady=(8, 0))
        ttk.Label(controls, text="黑棋 AI").grid(row=1, column=2, sticky="w", pady=(8, 0))
        self.black_ai_entry = ttk.Entry(controls, textvariable=self.black_ai_path_var, width=45)
        self.black_ai_entry.grid(row=1, column=3, columnspan=3, sticky="ew", padx=(4, 4), pady=(8, 0))
        ttk.Button(controls, text="选择…", command=lambda: self._choose_ai(self.black_ai_path_var)).grid(row=1, column=6, padx=(0, 8), pady=(8, 0))
        ttk.Button(controls, text="新开一局", command=self.start_game).grid(row=1, column=7, sticky="e", pady=(8, 0))

        ttk.Label(controls, text="白棋 AI").grid(row=2, column=2, sticky="w", pady=(6, 0))
        self.white_ai_entry = ttk.Entry(controls, textvariable=self.white_ai_path_var, width=45)
        self.white_ai_entry.grid(row=2, column=3, columnspan=3, sticky="ew", padx=(4, 4), pady=(6, 0))
        ttk.Button(controls, text="选择…", command=lambda: self._choose_ai(self.white_ai_path_var)).grid(row=2, column=6, padx=(0, 8), pady=(6, 0))
        button_frame = ttk.Frame(controls)
        button_frame.grid(row=2, column=7, sticky="e", pady=(6, 0))
        self.step_button = ttk.Button(button_frame, text="单步 AI", command=self.step_ai)
        self.step_button.pack(side="left")
        self.auto_button = ttk.Button(button_frame, text="自动运行", command=self.toggle_autoplay)
        self.auto_button.pack(side="left", padx=(6, 0))

        board_frame = ttk.LabelFrame(root, text="棋盘：点击空格落子", padding=6)
        board_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.canvas = tk.Canvas(board_frame, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="#E5B56C", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self._on_board_click)

        side = ttk.Frame(root)
        side.grid(row=1, column=1, sticky="ns")
        ttk.Label(side, textvariable=self.status_var, wraplength=330, justify="left").pack(fill="x", pady=(0, 8))
        ttk.LabelFrame(side, text="调试信息", padding=8).pack(fill="x")
        debug_box = ttk.Label(side, textvariable=self.debug_var, wraplength=330, justify="left")
        debug_box.pack(fill="x", pady=(4, 10))
        history_frame = ttk.LabelFrame(side, text="落子记录", padding=6)
        history_frame.pack(fill="both", expand=True)
        self.history = tk.Listbox(history_frame, width=48, height=28, font=("Consolas", 10))
        scroll = ttk.Scrollbar(history_frame, orient="vertical", command=self.history.yview)
        self.history.configure(yscrollcommand=scroll.set)
        self.history.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        ttk.Label(side, text="机机模式：单步可逐手观察；自动运行可暂停。\n人机模式：轮到 AI 时会自动响应。", wraplength=330, justify="left").pack(fill="x", pady=(10, 0))

    def _choose_ai(self, variable: tk.StringVar) -> None:
        path = filedialog.askopenfilename(title="选择 Gomoku AI 文件", filetypes=(("Python 文件", "*.py"), ("所有文件", "*.*")))
        if path:
            variable.set(path)

    def _on_mode_change(self) -> None:
        mode = self.mode_var.get()
        self.human_box.configure(state="readonly" if mode == "人机对战" else "disabled")
        self.black_ai_entry.configure(state="normal" if mode in ("人机对战", "机机对战") else "disabled")
        self.white_ai_entry.configure(state="normal" if mode == "机机对战" else "disabled")

    def _configuration(self) -> tuple[int, int, float]:
        board_size = int(self.board_size_var.get())
        win_length = int(self.win_length_var.get())
        time_limit = float(self.time_limit_var.get())
        validate_gui_config(board_size, win_length, time_limit)
        return board_size, win_length, time_limit

    def start_game(self) -> None:
        self._cancel_autoplay()
        try:
            board_size, win_length, _time_limit = self._configuration()
            self.game = GomokuGame(board_size, win_length)
            self.instances = {}
            self.ai_names = {}
            self.last_moves = {BLACK: None, WHITE: None}
            self.history.delete(0, tk.END)
            self.debug_var.set("新局已创建。等待第一步。")
            mode = self.mode_var.get()
            if mode == "人机对战":
                human_player = BLACK if self.human_player_var.get() == "黑棋 X" else WHITE
                ai_player = WHITE if human_player == BLACK else BLACK
                ai_class, ai_name = load_ai(self.black_ai_path_var.get())
                self.instances[ai_player] = ai_class(ai_player, board_size, win_length)
                self.ai_names[ai_player] = ai_name
            elif mode == "机机对战":
                black_class, black_name = load_ai(self.black_ai_path_var.get())
                white_class, white_name = load_ai(self.white_ai_path_var.get())
                self.instances = {BLACK: black_class(BLACK, board_size, win_length), WHITE: white_class(WHITE, board_size, win_length)}
                self.ai_names = {BLACK: black_name, WHITE: white_name}
            self._update_status()
            self.draw_board()
            if self._current_player_is_ai() and mode == "人机对战":
                self.after(100, self.step_ai)
        except (ValueError, FileNotFoundError, ImportError, AttributeError) as exc:
            messagebox.showerror("无法开始", str(exc), parent=self)

    def _current_player_is_ai(self) -> bool:
        return self.game is not None and self.game.current_player in self.instances

    def _human_player(self) -> int | None:
        if self.mode_var.get() != "人机对战":
            return None
        return BLACK if self.human_player_var.get() == "黑棋 X" else WHITE

    def _on_board_click(self, event) -> None:
        if self.game is None:
            self.status_var.set("请先点击“新开一局”。")
            return
        if self.game.is_finished:
            return
        if self.mode_var.get() == "机机对战" or (self.mode_var.get() == "人机对战" and self._current_player_is_ai()):
            self.status_var.set("当前轮到 AI，请等待或使用“单步 AI”。")
            return
        move = self._canvas_to_move(event.x, event.y)
        if move is None:
            self.status_var.set("请点击棋盘交叉点附近。")
            return
        try:
            player = self.game.current_player
            self.game.play_move(*move)
            self.last_moves[player] = move
            self._append_history(player, move, "人类", None)
            self._after_move()
        except InvalidMoveError:
            self.status_var.set("该位置不能落子，请选择棋盘内的空格。")

    def step_ai(self) -> None:
        if self.game is None:
            self.start_game()
        if self.game is None or self.game.is_finished:
            return
        if not self._current_player_is_ai():
            self.status_var.set("当前轮到人类，请点击棋盘落子。")
            return
        player = self.game.current_player
        opponent = WHITE if player == BLACK else BLACK
        board_for_ai = self.game.board_copy()
        before_call = copy.deepcopy(board_for_ai)
        _board_size, _win_length, time_limit = self._configuration()
        start = time.perf_counter()
        try:
            move = self.instances[player].get_move(board_for_ai, self.last_moves[opponent], time_limit)
            elapsed = time.perf_counter() - start
            if board_for_ai != before_call:
                raise RuntimeError("AI 修改了传入棋盘")
            if elapsed > time_limit:
                raise RuntimeError(f"AI 超时：{elapsed:.3f}s > {time_limit:.3f}s")
            if not isinstance(move, tuple) or len(move) != 2 or any(type(value) is not int for value in move):
                raise RuntimeError(f"AI 返回值不符合协议：{move!r}")
            self.game.play_move(*move)
        except (Exception,):
            self._cancel_autoplay()
            messagebox.showerror("AI 对局中断", "AI 未能完成合法落子。请查看 AI 路径、时限和控制台信息。", parent=self)
            raise
        self.last_moves[player] = move
        self._append_history(player, move, self.ai_names[player], elapsed)
        ai = self.instances[player]
        depth = getattr(ai, "last_completed_depth", "—")
        nodes = getattr(ai, "nodes_searched", "—")
        tactical_checks = getattr(ai, "tactical_checks", "—")
        reason = getattr(ai, "decision_reason", "第三方 AI 未提供")
        self.debug_var.set(
            f"{self.ai_names[player]}：耗时 {elapsed:.3f}s；完整深度 {depth}；搜索节点 {nodes}；战术检查 {tactical_checks}。\n"
            f"本手决策：{reason}。"
        )
        self._after_move()

    def _after_move(self) -> None:
        self.draw_board()
        self._update_status()
        if self.game is not None and self.game.is_finished:
            self._cancel_autoplay()
            return
        if self.mode_var.get() == "人机对战" and self._current_player_is_ai():
            self.after(80, self.step_ai)
        elif self.mode_var.get() == "机机对战" and self.autoplay:
            self._after_id = self.after(80, self.step_ai)

    def toggle_autoplay(self) -> None:
        if self.mode_var.get() != "机机对战":
            self.status_var.set("自动运行只用于机机对战；人机模式会在 AI 回合自动响应。")
            return
        if self.game is None:
            self.start_game()
        self.autoplay = not self.autoplay
        self.auto_button.configure(text="暂停" if self.autoplay else "自动运行")
        if self.autoplay:
            self.step_ai()

    def _cancel_autoplay(self) -> None:
        self.autoplay = False
        self.auto_button.configure(text="自动运行")
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

    def _append_history(self, player: int, move: tuple[int, int], actor: str, elapsed: float | None) -> None:
        prefix = "X" if player == BLACK else "O"
        suffix = "" if elapsed is None else f"  {elapsed:.3f}s"
        self.history.insert(tk.END, f"{self.game.move_count:>3}. {prefix} {actor:<24} {move}{suffix}")
        self.history.see(tk.END)

    def _update_status(self) -> None:
        if self.game is None:
            return
        if self.game.winner != EMPTY:
            self.status_var.set(f"游戏结束：{'黑棋 X' if self.game.winner == BLACK else '白棋 O'} 获胜，共 {self.game.move_count} 手。")
        elif self.game.is_draw:
            self.status_var.set(f"游戏结束：和棋，共 {self.game.move_count} 手。")
        else:
            actor = self.ai_names.get(self.game.current_player, "人类")
            stone = "黑棋 X" if self.game.current_player == BLACK else "白棋 O"
            self.status_var.set(f"当前：{stone}（{actor}），第 {self.game.move_count + 1} 手。")

    def _canvas_to_move(self, x: int, y: int) -> tuple[int, int] | None:
        if self.game is None:
            return None
        spacing = (CANVAS_SIZE - 2 * GRID_MARGIN) / (self.game.board_size - 1)
        col = round((x - GRID_MARGIN) / spacing)
        row = round((y - GRID_MARGIN) / spacing)
        if not (0 <= row < self.game.board_size and 0 <= col < self.game.board_size):
            return None
        target_x = GRID_MARGIN + col * spacing
        target_y = GRID_MARGIN + row * spacing
        if abs(x - target_x) > spacing * 0.42 or abs(y - target_y) > spacing * 0.42:
            return None
        return row, col

    def draw_board(self) -> None:
        self.canvas.delete("all")
        if self.game is None:
            self.canvas.create_text(CANVAS_SIZE / 2, CANVAS_SIZE / 2, text="点击“新开一局”开始", font=("Microsoft YaHei", 18), fill="#4A3320")
            return
        board_size = self.game.board_size
        spacing = (CANVAS_SIZE - 2 * GRID_MARGIN) / (board_size - 1)
        end = GRID_MARGIN + spacing * (board_size - 1)
        for index in range(board_size):
            position = GRID_MARGIN + index * spacing
            self.canvas.create_line(GRID_MARGIN, position, end, position, fill="#5B3A1D", width=1)
            self.canvas.create_line(position, GRID_MARGIN, position, end, fill="#5B3A1D", width=1)
            self.canvas.create_text(position, GRID_MARGIN - 22, text=str(index), fill="#3B2819")
            self.canvas.create_text(GRID_MARGIN - 22, position, text=str(index), fill="#3B2819")
        if board_size >= 9:
            for row, col in ((board_size // 2, board_size // 2), (2, 2), (2, board_size - 3), (board_size - 3, 2), (board_size - 3, board_size - 3)):
                x, y = GRID_MARGIN + col * spacing, GRID_MARGIN + row * spacing
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#5B3A1D", outline="")
        radius = min(18, spacing * 0.40)
        for row in range(board_size):
            for col in range(board_size):
                stone = self.game.board[row][col]
                if stone == EMPTY:
                    continue
                x, y = GRID_MARGIN + col * spacing, GRID_MARGIN + row * spacing
                color = "#171717" if stone == BLACK else "#F4F0E5"
                outline = "#000000" if stone == BLACK else "#8B8172"
                self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline=outline, width=2)
        if self.game.winning_line:
            points = []
            for row, col in self.game.winning_line:
                points.extend((GRID_MARGIN + col * spacing, GRID_MARGIN + row * spacing))
            self.canvas.create_line(*points, fill="#E53E3E", width=4)
        if self.game.last_move is not None:
            row, col = self.game.last_move
            x, y = GRID_MARGIN + col * spacing, GRID_MARGIN + row * spacing
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#E53E3E", width=2)


def main() -> None:
    app = GomokuGui()
    app.mainloop()


if __name__ == "__main__":
    main()
