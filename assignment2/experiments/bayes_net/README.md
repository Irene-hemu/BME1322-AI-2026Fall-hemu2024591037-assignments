# Bayesian Network 实验总索引

本目录记录 MNIST 手工 Bayesian Network 的特征、依赖、结构、失败分析和敏感性研究。课程提交代码位于项目根目录；本目录保存研究过程和证据。

## 研究主线

V0.1 研究的问题是：在有限手工离散特征和 CPT 复杂度下，哪些特征能够互补，少量依赖边能否改善联合概率表达，以及模型失败主要来自特征表示、离散化、二值化还是概率结构。

V0.1 已冻结。V0.2 新实验建议放在 `experiments/bayes_net/v0_2/`，V0.3 放在 `v0_3/`，V0.4 放在 `v0_4/`；不迁移历史目录，也不预先建立大量空目录。

## V0.4 实验导航（当前）

V0.4 研究的问题是：现有 U/L 轮廓特征是否因为把左右边界偏差合并成一个标量，导致 2/3/5 的上下开口方向表示不足。阶段报告见 [`v0_4/V0_4_stage_report.md`](v0_4/V0_4_stage_report.md)。

| 目录 | 研究问题 | 状态 |
|---|---|---|
| `v0_4/01_error_analysis/` | 复现 V0.3 最优基线并分析 2/3/5 错误图像与特征 | 已完成 |
| `v0_4/02_feature_study/` | 43 个候选特征诊断、12 节点组合、局部替换、曲率候选 | 已完成 |
| `v0_4/03_dag_discretization/` | CMI、18 个 DAG 对照、状态预算与 alpha、CPT 稀疏性 | 已完成 |
| `v0_4/04_final_model/` | 冻结配置、官方测试、每类指标、最终审计 | 已完成 |

最终冻结模型为 12 节点 **D6-waist**：

- 特征：Tu、Tl、V、Ht、Hb、H、A、UL、UR、LL、LR、WR；
- T=64，FI-MDL 2–5 状态，alpha=1.0；
- 6 条边：`H→A`、`Ht→Hb`、`Tu→Ht`、`UL→WR`、`Tl→LL`、`V→H`。

关键结果：

| 模型 | 数据 | Accuracy | Macro-F1 | Log Loss |
|---|---|---:|---:|---:|
| V0.2 D6b | 官方测试 | 0.8199 | 0.8171 | 0.5663 |
| V0.4 | 54k 三折 OOF | 0.9157 | 0.9149 | 0.2872 |
| V0.4 | 官方测试 | **0.9242** | **0.9234** | **0.2459** |
| Pixel-NB | 官方测试 | 0.8433 | 0.8416 | 3.1528 |

V0.4 的 2/3/5 主要错误对从 V0.2 的 `2→3 177`、`3→2 169`、`3→5 98`、`5→3 114`、`2→5 69`、`5→2 75` 降至 `35、26、63、70、2、7`。课程最终报告见根目录 [`report.md`](../../report.md)。

## V0.3 实验导航（已结束）

| 目录 | 研究问题 | 状态 |
|---|---|---|
| `v0_3/diagnostics/ul_orientation_v0_3_01/` | U/L 的实际几何含义与 2/3/5 分布 | 已完成 |
| `v0_3/diagnostics/ul_quantization_audit_v0_3_02/` | Q4 是否合并方向信息 | 已完成 |
| `v0_3/discretization/v0_3_03_supervised_repair/` | 修复后的监督离散化基线 | 已完成 |
| `v0_3/discretization/v0_3_04_mdl/` | Fayyad–Irani MDL 解析 | 已完成 |

V0.3 的主要结论是：方向保持型 Q4 有小幅收益；MDL 在 H04+D6b 上把 OOF Accuracy 从 0.8155 提升到 0.8293。V0.4 在此基础上继续修改连续特征。


## V0.2 实验导航（已结束）

| 目录 | 研究问题 | 状态 |
|---|---|---|
| `v0_2/representation_diagnostics/` | 原有手工特征的碰撞、阈值和信息缺口 | 已完成 |
| `v0_2/feature_pool_diagnostics/` | 多方向候选特征池的统计、冗余和稳定性 | 已完成；监督切分为参考诊断 |
| `v0_2/feature_nb_supervised/` | 特征组合与有限监督离散切分比较 | 已完成 |
| `v0_2/feature_nb_incremental/` | 增量特征、上下轮廓代理与 H04 | 已完成 |
| `v0_2/dag_structure_study/` | 固定 H04 上的人工 DAG 对照 | 已完成 |
| `v0_2/final_model_selection/` | D6b 冻结与官方测试比较 | 已完成 |
| `v0_2/final_diagnostics/` | 冻结模型的状态、碰撞、CPT 和错误诊断 | 已完成 |

V0.2 阶段报告见 [`v0_2/V0_2_stage_report.md`](v0_2/V0_2_stage_report.md)，最终 12 特征图鉴见 [`v0_2/feature_atlas/feature_atlas.md`](v0_2/feature_atlas/feature_atlas.md)。最终冻结模型为 D6b/H04；中间方案和修复前结果仅用于历史审计。

## V0.1 实验导航

| 目录 | 研究问题 | 状态 | 关键结果 |
|---|---|---|---|
| `feature_diagnostics_v0_1/` | 特征分布、覆盖、相关和条件互信息 | 已完成 | 发现区域密度、宽高比和对称性存在依赖；孔洞采用 `0、1、2+` |
| `feature_nb_ablation_v0_1/` | 手工特征 NB 中单个特征的初步价值 | 已完成 | 下部密度和宽高比有额外价值，左部密度删除后有小幅上升 |
| `dag_evidence_v0_1/` | 为人工 DAG 提供条件依赖证据 | 已完成 | (I(L;R\mid Y,A)=0.0595) bit，低于 (I(L;R\mid Y)=0.3248) bit |
| `dag_comparison_v0_1/` | 比较 D0、D1、D2 | 已完成 | 固定验证协议下 D1 Accuracy 0.5027，D0 0.4697 |
| `failure_analysis_v0_1/` | 分析 OOF 错误、碰撞和表示瓶颈 | 已完成 | 跨类别碰撞样本比例 85.57%，多数类别经验准确率 67.60% |
| `sensitivity_v0_1/` | 比较 Q=2/3/4 和 T=64/96/128 | 已完成 | E4 (T=64,Q=3) OOF Accuracy 0.5226；E3 (T=128,Q=4) 为 0.5113 |

关键阶段报告：[V0_1_stage_report.md](V0_1_stage_report.md)。

## V0.1 共同协议

- 数据：官方训练集的固定 54,000/6,000 划分；索引和元数据位于 `assignment2-data/assignment2-data/mnist/splits/`。
- OOF：Failure Analysis 和 Sensitivity 使用训练子集内部三折，种子为 `2024591037`。
- 特征：十个手工特征，列顺序和定义由 `src/bayes_net_features.py` 及对应配置记录。
- 孔洞：背景 4 邻域连通区域，状态为 `0、1、2+`。
- 模型：`bayes_net.py` 中的通用 CPT 和 D1/D0/D2 配置，默认 Laplace (alpha=1.0)。

## V0.2 复用资产

V0.2 应直接复用：

- `bayes_net.py` 的公开接口、DAG 配置、状态数参数化、CPT 训练和对数推理；
- `src/bayes_net_features.py` 的连续特征和离散化接口；
- 固定数据索引、元数据和三折 OOF 协议；
- `experiments/bayes_net/tools/` 中的诊断、DAG 证据、失败分析和敏感性脚本；
- 现有错误样本、碰撞统计和 CPT 诊断的输出格式。

新实验只增加配置和最小必要脚本，不复制一套模型实现。新结果必须同时记录特征版本、二值化阈值、离散化切分点、DAG、平滑系数、数据划分和 Git commit。

## 发现的文档待修正项

当前代码和三状态训练统计显示 `hole_count=2+` 为 5,193/54,000，约 9.62%；该数值已同步修正到 `V0_1_stage_report.md`。此前的 1.18% 对应旧四状态版本中的 `3_or_more`，不应用于当前三状态协议。

区域密度边界与代码一致：行区间为 `[0:9]`、`[9:19]`、`[19:28]`，列区间同理。阶段报告目前无需因边界问题修正。

在人工确认前，不要把上述比例写入新的课程最终报告，也不要修改历史实验数据。
