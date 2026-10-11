# 实验时间线

## 2026-10-11 · 本文方法 F 与最终报告整理

组合方法 BF 经防守反击检查修复形成本文方法 F。F 对 B0 的六配置、32 局五秒换色比较取得 28 胜 3 负 1 和，得分率 89.1%，见[09 批次](final_evidence/09_final_vs_b0_kge5/README.md)。报告第二章说明设计与理论，第三章保留机制实验和整体结果。F 的两配置各 20 局随机主验收、12 局补充随机配置及 24 局自对弈已完成，无协议违规，见[最终验收](final_evidence/10_final_validation/README.md)。

下列记录保留各次迭代当时的实验对象与观察。旧 BF 战术标签的后续解释见[反击修复](../docs/VCT_COUNTERATTACK_FIX.md)。

## 2026-10-09 · 扩展安静开局与架构组消融

- `final_evidence/01_baseline_comparison/results/expanded_quiet_matches_5openings/`：7×7/K=4、9×9/K=4、9×9/K=5 各五个安静开局并换色，共 30 局；BF 以 22:8 领先 B0。
- `final_evidence/04_architecture_ablation/results/`：按威胁空间、候选排序、评价、搜索加速、时间控制五层进行组消融，并给出层级归因。
- `../evaluation/summarize_architecture_ablation.py`：重新生成总体与组消融机器可读汇总。

## 2026-10-08 · B0/BF 冻结与统一 5 秒总体复验

从真实 Git 提交 `6e048f5` 冻结课程基础 Alpha--Beta 为 B0，并将重构前当前最终版冻结为 BF。两版分别完成全部 88 个课程主要 `(N,K)` 配置、两档短预算的 176 次协议压力检查；BF 零违规，B0 在 5 ms 条件下一次越界约 0.73 ms。七道战术题、每题三次、每步 5 秒时，B0 为 15/21，BF 为 21/21；差异来自开放三连防守和独立对手 VCT 防守。三组随机安静开局换色对打共六局，双方各 3 胜 3 负且全部由黑方获胜，只能判定该小样本受颜色主导。冻结源码、逐手棋谱、合规数据、战术数据与最终模块消融的统一解释见 [B0/BF 五秒验证](final_evidence/01_baseline_comparison/results/README.md)。

| ID | 日期 | 主题 | 状态 | 结论 | 记录 |
| --- | --- | --- | --- | --- | --- |
| E001 | 2026-09-30 | A4/B1 历史证据核查 | completed（数据核查） | 局部战术改善有证据；整体增强待验证 | [核查报告](archive/historical_runs/E001_legacy_audit/notes.md) |
| E002 | 2026-09-30 | 配对评测体系流程验证 | completed（流程验证） | B1 对战术基线快速赛 16 局得分率 0.875；正式赛待运行 | [原始记录](../evaluation/runs/E002_B1_smoke/) |
| E006 | 2026-09-30 | 通用威胁、排序、迭代加深与置换表 | completed（局部验证） | 5/5 战术题通过；预算利用率提高；棋力结论待消融与正式配对赛 | [实验记录](archive/historical_runs/E006_iterative_search/notes.md) |

E002 起使用冻结开局配对赛；快速赛只验证流程与初步差异，不能据此宣布版本晋级。

## 2026-10-04 五轮迭代

| ID | 内容 | 决定 | 证据 |
| --- | --- | --- | --- |
| E007 | 全流程截止时间、超时恢复 | 保留可靠性改进 | [记录](archive/historical_runs/E007_time_budget/notes.md) |
| E008 | 根节点共享 Alpha | 同深度节点减少 67.3%，保留 | [记录](archive/historical_runs/E008_root_alpha/notes.md) |
| E009 | 内部节点直接胜着与防守保障 | 保留；配置间有退步 | [记录](archive/historical_runs/E009_forcing_moves/notes.md) |
| E010 | 独立胜点加权评价 | 对局没有收益证据，不采用 | [记录](archive/historical_runs/E010_evaluation/notes.md) |
| E011 | 预检预算、有限延伸、局部扫描、自我对弈超时修复 | 选用第三版，未完成正式晋级赛 | [记录](archive/historical_runs/E011_leaf_extension/notes.md) |
| E029 | 中等棋力六局回放 | 保留分析 | [定位 VCT 形成时刻与空间威胁缺口](archive/historical_runs/E029_medium_games/notes.md) |
| E030 | 窗口支持候选排序 | 未采用 | [测试通过但重型题节点下降约 38%](archive/historical_runs/E030_window_ordering/notes.md) |
| E031 | 再次对弈复核与 VCT 消融 | 保留分析 | [VCT 有局部作用，未证明整体棋力提高](archive/historical_runs/E031_recheck/notes.md) |
| E032 | 多方向窗口交汇评价 | 保留 | [关键局面改正；三局消融由 0 分变为两胜一和](archive/historical_runs/E032_compound_eval/notes.md) |
| E033 | 跨规则配对 | 保留证据 | [六局得分率 0.583，无规则退化](archive/historical_runs/E033_generalization/notes.md) |
| E034 | 防守权重 1.1 | 未采用 | [六局得分率 0.333，15×15 两局全负](archive/historical_runs/E034_defensive_weight/notes.md) |


## 2026-10-08 六轮结构改进

| 轮次 | ID | 结构改进 | 证据与决定 |
| --- | --- | --- | --- |
| 1 | E032 | 复合多方向窗口评价 | 关键继续局面由三负变为两胜一和，保留 |
| 2 | E035 | 双向根节点 VCT 防守 | 独立 9×9/K=4 局面完成对手 VCT 否证，[记录](archive/historical_runs/E035_bidirectional_vct/notes.md) |
| 3 | E037 | 复合风险门控与依赖感知 VCT 排序 | 关键落点稳定为 `(9,7)`；跨规则无违规，[记录](archive/historical_runs/E037_compound_vct_order/notes.md) |
| 4 | E038 | 根节点远距多方向交汇候选 | 独立局面发现 `(4,4)`；换色配对无退化，[记录](archive/historical_runs/E038_remote_intersections/notes.md) |
| 5 | E041 | 三值 VCT 证明与败着筛选 | 65 项测试、六道性能题通过；换色配对中性，[记录](archive/historical_runs/E041_three_state_vct/notes.md) |
| 6 | E043 | 一步胜点局部精确扫描 | 66 项测试通过；重型题深度 3→4，[记录](archive/historical_runs/E043_local_win_scan/notes.md) |

E039 节奏加权、E040 VCT 反先防守和 E042 叶端 VCT 延伸均已实现并验证，因换色对局退步、树宽扩大或防守回归失败而撤回，不计入六轮正式改进。

## 2026-10-08 第二组六轮迭代

| 轮次 | ID | 方法 | 结果与决定 |
| --- | --- | --- | --- |
| 1 | E044 | 威胁证明全路径局部胜点扫描 | 重型题深度 3→4，换色配对中性，保留 |
| 2 | E045 | 三值 VCT 子树置换表 | 深度 4、换色配对中性，保留 |
| 3 | E046 | 第二强方向驱动的候选排序 | 重型题节点 1415→1191，深度 4，保留 |
| 4 | E047 | 带全窗回退的渐进窗口 | 发生重搜且深度降为 3，撤回 |
| 5 | E048 | 逐层截断着排序 | 性能题深度 4，15×15 配对得分率 0.25，撤回 |
| 6 | E049 | 按层递减的普通候选宽度 | 配对中性但未提高完整深度，撤回 |

六轮均执行 66 项回归、六道 1 秒性能题和 7×7/K=3、9×9/K=4、15×15/K=5 冻结开局换色配对；原始数据见对应实验与 `evaluation/runs/` 目录。

## 2026-10-08 最后五轮 E050--E054

| ID | 方法 | 决定 | 主要证据 |
| --- | --- | --- | --- |
| E050 | 缺两子窗口图检测双威胁 | 保留 | 与逐点试下等价；三组换色配对中性 |
| E051 | 缺两子图防守覆盖排序 | 撤回 | 节点下降但完整深度未提高，单位节点成本过高 |
| E052 | 原始局面置换键 | 保留 | 固定深度值一致；同预算节点 621→783；配对中性 |
| E053 | 绝对上限时间余量 | 保留 | 5 秒节点 3944.5→4274；176 次短时复验零违规 |
| E054 | 窗口图生成 VCT 威胁明细 | 保留 | 明细集合等价；72 项测试；三组配对中性 |


## 2026-10-08 统一 5 秒回顾性消融

为避免把不同历史轮次的预算、开局和源码混在一起，新增统一矩阵：[unified_5s_ablation/README.md](final_evidence/03_module_ablation/results/README.md)。11 个单变量变体在同一 5 秒预算、同一固定开局和同一运行环境下完成六道战术题、三次重型题和两配置换色对局；全部为 6/6，全部对局零违规。E050 的两个窗口图用途和 E055 的三个阶段上限均已拆成单变量。

连续重型批次把最终基线放在前后两端，均完成深度 5，节点漂移约 1.4%。E044 消融是唯一降至深度 4 的版本；E046 消融在相同深度下节点增加约 45%；E035 在独立 VCT 防守局面由正确变为错误。所有两配置配对均为 2 胜 2 负，说明小样本受颜色主导，只用于排除明显回归，不支持模块级棋力排名。完整数字、结论边界与复现入口见统一矩阵说明。

## 2026-10-08 · E055：5 秒适配与随机负局审计

原随机负局由四手开局预置的强制败势引起：随机方一步产生两个直接胜点，AI 接管时已无法全防。评测器现过滤当前方的一步双威胁，K=3 使用空盘和独立随机种子。搜索的战术预检、己方 VCT、对方 VCT 防守分别封顶 0.50、0.50、1.50 秒。修正后的三组规则 5 秒评测为 12 胜 0 负、42 次调用零违规；详见 [记录](archive/historical_runs/E055_five_second_adaptation/notes.md)。
