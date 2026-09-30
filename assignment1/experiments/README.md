# 迭代工作区使用说明

先看 [进度与实验日志](LOGBOOK.md)，查全部实验看 [索引](INDEX.md)，提出想法看 [想法清单](../docs/IDEAS.md)。

## 目录与职责

```text
assignment1/
├── gomoku_ai.py                 当前默认协议 AI，保持独立可加载
├── gomoku_game.py / gui.py      规则与交互
├── report.md                   面向课程提交的报告
├── docs/
│   ├── PROJECT_PLAN.md         原里程碑与验收要求
│   ├── IDEAS.md                假设、优先级、否定条件
│   ├── ISSUES.md               缺陷、复现与处理
│   └── EXPERIMENT_PROTOCOL.md  实验纪律与指标
├── tests/fixtures/             经过校验、可重复使用的局面
├── benchmarks/                 运行、统计与验证脚本
└── experiments/
    ├── README.md               本说明
    ├── LOGBOOK.md              当前进度与按时间追加的实验报告日志
    ├── INDEX.md                每个实验一行
    ├── templates/
    │   ├── manifest.json       运行配置和来源模板
    │   └── notes.md            实验报告模板
    ├── runs/
    │   ├── README.md
    │   └── E001_legacy_audit/  已有数据的核查记录
    ├── versions/README.md      历史版本与候选管理
    ├── reviews/README.md       大阶段验收入口
    └── E001_legacy_audit/raw/ *.json 历史实验的原始证据
```

后续运行目录示例（示例名称不表示已完成）：
```text
runs/E002_iterative_deepening/
├── manifest.json          开始前记录目的、版本、时限、种子、开局、命令
├── notes.md               假设 → 方法 → 结果 → 局限 → 决定
├── source/                实际候选与基线源码快照、配置
├── raw/                   首次运行原始棋谱、逐步耗时、stdout/stderr
├── derived/               由原始数据生成的汇总和图表
└── cases/                 该实验新发现的失败局面，校验后纳入 fixtures
```

## 一次迭代的操作顺序

1. 在 IDEAS 中选择一个 H 编号；明确本次只改变什么，以及怎样判定失败。
2. 在 INDEX 注册下一个 E 编号，创建 runs/E编号_简短名称/，由 templates 复制 manifest 和 notes。
3. 固定基线与候选，填写实际源码 SHA-256、Git 状态、配置、环境、预算、数据划分。未提交源码必须保存快照；单独记录 HEAD 无法复现实验。
4. 先跑相关正确性回归，再做串行计时和配对比赛。已有脚本用 --output 指向该实验 raw/ 下的不同文件。
5. 从原始数据生成 derived/；notes 写真实结果与局限。失败、超时、异常也记录。
6. 更新 LOGBOOK 与 INDEX；结论足够可靠后，在 report.md 引用 E 编号和证据路径。

例如（创建 E002 目录后执行，实验编号仅为示意）：
```powershell
python -m unittest discover -s assignment1/tests -v
python assignment1/benchmarks/run_performance.py assignment1/gomoku_ai.py --repeats 5 --time 1.0 --output assignment1/experiments/runs/E002_iterative_deepening/raw/performance.json
```

现有运行器仍允许覆盖输出。运行前检查路径不存在；重跑分配新 E 编号。当前没有自动更新日志的后台任务，后续每次迭代结束都须实际补写记录。

## 实验状态

planned → running → completed / failed / interrupted。completed 只表示执行完毕；是否采用由 notes 的“采用 / 放弃 / 待验证”独立决定。

开发、验证、保留集分开；同局面的旋转镜像归同一组。测试集尚未创建时记录缺失，不能用空数据集表示通过。
