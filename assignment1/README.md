# Assignment 1：广义五子棋

本目录是 BME1322 Assignment 1 的正式提交目录。程序实现可配置的 $N\times N$、$K$ 连珠游戏，支持人人、人机和机机三种模式。正式参赛 AI 位于 `gomoku_ai.py`，符合课程 Gomoku AI Protocol v1。

## 运行环境

- Python 3.10 或更高版本；
- 算法和界面仅使用 Python 标准库；
- 图形界面使用 Python 自带的 Tkinter。

`requirements.txt` 无第三方依赖。

## 项目目录与阅读顺序

```text
assignment1/
├── report.md                 # 设计、关键迭代与实验结论
├── main.py / main_cli.py     # GUI 与命令行入口
├── gui.py                   # 棋盘交互、参数设置与对局显示
├── gomoku_game.py            # 广义规则与终局判断
├── gomoku_ai.py              # 可独立加载的正式 AI
├── ai_loader.py / random_ai.py
├── requirements.txt
├── tests/                   # 规则、协议、搜索与界面逻辑测试
├── experiments/
│   ├── final_evidence/      # 最终验收、整体比较与机制实验
│   ├── key_iterations/      # 按问题组织的七个关键阶段
│   ├── TIMELINE.md          # 完整迭代时间线
│   ├── refactor_candidates/ # 结构、评价与搜索的扩展方案
│   └── archive/             # 历史源码、逐轮研究与原始记录
├── evaluation/              # 配对评测工具及部分历史对局数据
├── benchmarks/              # 战术题、性能测量与棋谱分析
├── tools/                   # 可选 PDF 构建脚本及其依赖说明
└── docs/                    # 要求对照、设计记录与早期文稿
```

建议按下面顺序阅读：

1. **理解设计与结果**：[report.md](report.md)。先读第 1 节的问题和第 3 节的实验结果，再看算法细节。
2. **核查证据**：[最终证据入口](experiments/final_evidence/README.md)。F 对 B0 的整体比较、反击修复、BF 的机制消融与扩展方案分别对应报告中的设计和实验。
3. **了解取舍**：[关键迭代](experiments/key_iterations/README.md)与[时间线](experiments/TIMELINE.md)。这里记录问题、改动、实验观察与方案选择。
4. **运行或检查实现**：使用下方启动命令；核心算法见 [gomoku_ai.py](gomoku_ai.py)，原始历史记录按需查阅 [archive](experiments/archive/README.md)。

正式提交采用 **本文方法（F）**，由组合方法 BF 加入防守反击检查形成，唯一 AI 入口为 `assignment1/gomoku_ai.py`，身份见 [FINAL_SUBMISSION.json](FINAL_SUBMISSION.json)。旧 BF、B0 与 R1/D1/X 系列保存在实验目录，不作为其他提交入口。版本目录与实验快照说明见 [版本管理](docs/VERSION_MANAGEMENT.md)。

## 启动游戏

以下命令均从仓库根目录执行。

### 图形界面

```powershell
python assignment1/main.py --gui
```

GUI 支持修改棋盘边长 $N$、连珠数 $K$、每步时限和双方 AI 文件，并提供人人、人机、机机三种模式。机机模式可以单步执行或自动运行。

### 命令行界面

```powershell
# 人人对战
python assignment1/main.py --mode pvp --board 9 --win 4

# 人机对战；人类默认执黑
python assignment1/main.py --mode pva --board 9 --win 4 --time 5

# 机机对战；默认使用正式 AI 对随机 AI
python assignment1/main.py --mode ava --board 9 --win 4 --time 5
```

人类落子输入 `行 列`，例如 `3 7`；输入 `q` 可退出。人机模式可用 `--human-player 2` 让人类执白。`--ai`、`--black-ai` 和 `--white-ai` 可以加载其他符合课程协议的 AI 文件。

运行器限制：CLI 和 GUI 同步调用外部 AI，返回后才检查耗时；不能强制中断不返回的第三方 AI，GUI 计算期间也会阻塞界面。GUI 还允许实例通过 `enforces_time_limit=False` 跳过返回后的计时检查，因此这些入口不属于严格隔离的超时裁判。正式 `gomoku_ai.py` 自行管理搜索截止时间，并不使用这一豁免。

## 自动测试

```powershell
python -m unittest discover -s assignment1/tests -v
```

测试覆盖广义规则、三种对战模式、统一 AI 协议、限时返回、搜索正确性、GUI 配置逻辑和关键算法回归。

## 正式文件

| 文件 | 作用 |
| --- | --- |
| `gomoku_ai.py` | 教师裁判直接加载的最终 AI |
| `main.py` | 统一启动入口 |
| `main_cli.py` | 三种命令行对战模式 |
| `gui.py` | Tkinter 图形界面 |
| `gomoku_game.py` | 棋盘、合法落子、胜负与和棋判定 |
| `ai_loader.py` | 按统一协议加载 AI 文件 |
| `random_ai.py` | 随机合法落子基线 |
| `requirements.txt` | 运行依赖说明 |
| `report.md` | 正式实验报告 |

## 报告与实验

- [正式报告](report.md)
- [实验与证据入口](experiments/README.md)
- [最终证据](experiments/final_evidence/README.md)
- [关键迭代主线](experiments/key_iterations/)
- [完整实验时间线](experiments/TIMELINE.md)

实验目录分为最终证据、关键迭代和历史归档。整体结果以 F 对 B0 的六配置五秒换色对局为主：28 胜 3 负 1 和，得分率 89.1%。BF 的历史对局与消融用于解释组合形成过程及机制如何影响决策与计算；F 已完成五配置各 20 局、共 100 局随机验收和 24 局自对弈，均无协议违规。

## 提交材料与复现

首次阅读只需报告、运行说明和[实验结果入口](experiments/final_evidence/README.md)。详细棋谱、源码快照和历史迭代保留在对应目录，供需要复核时查阅。正式 AI、游戏和测试使用标准库；可选的报告制图脚本另需 Matplotlib，Windows 下使用微软雅黑字体，不影响运行游戏。

最终核查见[作业要求与提交检查](docs/SUBMISSION_AUDIT_2026-10-11.md)。课程下载副本、编辑备份、缓存和进程日志保留本地并通过 `.gitignore` 排除。
