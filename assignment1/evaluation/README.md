# 迭代评测体系

这里是算法迭代的统一评测入口。它与 `benchmarks/` 的关系是：`benchmarks/` 保存单局运行、战术检查等基础工具；本目录固定比较规则、对手、开局、版本身份和结果格式。

## 评测原则

1. 每个候选先通过协议与开发战术回归检查，再与“上一最佳版本”和冻结对手池比赛；一轮只验证一个主要改变。
2. 主结果来自配对比赛：同一个开局连续下两局，候选与对手交换黑白；研究版本比较使用预置开局；课程随机对手验收使用空盘，并报告每配置至少 20 局的胜率和平均每步时间。
3. 候选 AI 严格遵守本轮时限；外部 AI 可使用独立的较长硬上限，超时后由父进程终止，确保整轮不会被拖住。非法落子、修改输入或异常同样判负。
4. 结果分别按对手、`(N,K)` 和时间档统计。得分率为 `(胜局 + 0.5 × 和局) / 完成局数`；不得只报告总分。
5. `tests/fixtures/` 中的少量局面只用于快速回归。棋力结论以配对比赛为准。

## 目录

- `configs/suite_v2.json`：当前默认套件；固定随机种子的六组分层抽样规则和开局生成方式。
- `openings/`：可追溯的合法开局；同一文件内的开局不得互为旋转、镜像或同一棋谱的近邻截面。
- `external/`：外部规则校验和外部对手适配层。它们不进入最终提交 AI。
- `runs/`：每次实际实验的原始记录与自动汇总；该目录由运行命令创建。

## 运行一轮

在仓库根目录执行：

```powershell
python assignment1/evaluation/run_suite.py assignment1/gomoku_ai.py assignment1/benchmarks/opponents/tactical_baseline.py --label C01 --output assignment1/evaluation/runs/E002_C01
```

命令先执行 `preflight.json` 中记录的赛前检查：五道开发战术题、合法返回、输入棋盘不变和时限；任一失败将阻止候选进入对弈。通过后写入 `manifest.json`、`games.json`、`summary.json` 和便于阅读的 `report.md`。报告按六组规则列出局数、得分和得分率；`manifest.json` 保存两份 AI 的 SHA-256、随机种子、实际抽取的规则、生成的开局和运行时间。

当前套件从 `5≤N≤15、3≤K≤N` 的完整规则空间做六个分层抽样：`K=3`、`K=N`、小棋盘、中棋盘、大棋盘和全域一般配置各一组。它不能在一轮内穷尽全部 88 组规则；更换套件种子后运行多轮，可以逐步扩大覆盖范围，同时每轮仍可精确复现。

外部 AI 使用较长时间预算时添加：

```powershell
python assignment1/evaluation/run_suite.py assignment1/gomoku_ai.py path/to/external_adapter.py --opponent-kind external --external-time 15 --label C01-vs-external --output assignment1/evaluation/runs/E003_external
```

## 晋级规则（v2）

- 可靠性门槛：全部完成局无违规；少量规则/协议回归测试必须通过。
- 主评测：六组分层抽样规则，每组 12 个开局并交换先后手，正式模式共 144 局。
- 候选替代上一最佳版本前，六项中不得有三项得分率低于 0.45，且等权平均得分率不得低于 0.55。样本不足、未完成或存在候选违规时结论为“证据不足”。
- `0.1s/步`用于压力检查，`1s/步`用于日常筛选，`5s/步`用于正式验收；它们分别比较，不能混合。

这些阈值是版本选择的保守起点，并非统计显著性声明。每次正式轮次都保留配对结果、开局和棋谱，积累足够样本后再加入置信区间。
