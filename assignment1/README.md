# Assignment 1：广义五子棋

日常迭代入口：[进度与实验日志](experiments/LOGBOOK.md) · [目录和操作流程](experiments/README.md) · [实验索引](experiments/INDEX.md) · [算法想法](docs/IDEAS.md)。每轮迭代完成后更新实验记录，再将有证据的结论写入报告。

当前完成 A0–A4：规则引擎、搜索 AI、三种命令行对战模式、记录、战术题与报告初稿。后续进入阶段一总评和棋力提升实验。

## 当前可运行检查

在仓库根目录执行：

```powershell
python -m unittest discover -s assignment1/tests -v
```

测试会读取教师随题目发布的 `assignment-1-code/arena.py`，将随机合法棋局的胜负判断与课程裁判进行对照。

运行 A2 的两局示例，并把完整棋谱写入 JSON：

```powershell
python assignment1/benchmarks/run_match.py assignment1/benchmarks/opponents/tactical_baseline.py assignment1/random_ai.py --board 9 --win 4 --time 1.0 --games 2 --output assignment1/experiments/runs/E002_example/raw/a2-smoke.json
```

检查战术基线在开发战术题上的选择：

```powershell
python assignment1/benchmarks/run_tactics.py assignment1/benchmarks/opponents/tactical_baseline.py --tier A2
```

测量固定战术题上的速度、搜索节点和正确率，并保存可比较的实验记录：

```powershell
python assignment1/benchmarks/run_performance.py assignment1/gomoku_ai.py --repeats 5 --time 1.0 --output assignment1/experiments/runs/E002_example/raw/performance-current.json
```

性能测试衡量用时与回归题；棋力测试使用 `run_match.py`，并至少交换一次先后手。每次调整搜索逻辑前先提交或保留当前版本，再比较“战术题通过率、单步最长用时、对局胜率”三项数据。

## 玩一局

以下命令均在仓库根目录运行；人类落子输入 `行 列`，例如 `3 7`，输入 `q` 可退出当前人类对局。

```powershell
# 人人对战
python assignment1/main.py --mode pvp --board 9 --win 4

# 人机对战：人类默认执黑；可通过 --human-player 2 执白
python assignment1/main.py --mode pva --board 9 --win 4 --time 1.0

# 机机对战：默认 A3 Alpha-Beta 对随机 AI
python assignment1/main.py --mode ava --board 9 --win 4 --time 1.0
```

`--ai`、`--black-ai`、`--white-ai` 可指定其他符合课程协议的 AI 文件。默认 AI 路径与入口文件绑定；显式传入相对路径时，它相对于启动命令所在目录解析。

## 图形界面

```powershell
python assignment1/main.py --gui
```

界面默认使用常规 15×15、五连胜规则，并提供更大的棋盘画布；仍可按作业要求修改 N、K、时限与 AI 路径。点击棋盘交叉点可在人类回合落子；机机模式提供“单步 AI”和“自动运行/暂停”。右侧会显示每步历史、AI 耗时、完整搜索深度与节点数，用于观察与调试。

## 当前文件

- `gomoku_game.py`：棋盘、落子、胜负与和棋规则。
- `tests/test_rules.py`：A1 规则测试。
- `docs/REQUIREMENTS_MAP.md`：题目要求与当前证据。
- `docs/LEARNING_NOTES.md`：MiniMax 与 Alpha-Beta 的 A0 学习材料。
- `docs/PROJECT_PLAN.md`：完整项目计划。
- `benchmarks/match_runner.py`：A2 对局、记录和重放。
- `tests/fixtures/tactics_dev.json`：第一批开发战术题。
- `main.py` 与 `main_cli.py`：三种命令行对战模式。
- `gui.py`：Tkinter 图形界面与对局观察面板，显示本手决策原因和终局胜线。
- `benchmarks/run_performance.py`：固定局面的速度、节点数与回归题性能测试。
- `report.md`：当前设计与验证的报告初稿。
