# V0.2 Final Model Diagnostics

V0.2 已结束；最终特征定义见 [H04 Feature Atlas](../feature_atlas/feature_atlas.md)，本目录只保留冻结 D6b 的诊断结果，不用于继续优化模型。

## 说明

本目录是基于当前已有结果完成的诊断性输出。冻结模型为 D6b：H04 的 12 个特征、T=64、Q=4、`hole_count=0/1/2+`、alpha=1.0，额外边为 `H→A、H→L、G→Tu、G→Tl、Tu→U、Hb→Rv`。

测试集预测指标与冻结记录一致：Accuracy `0.8199`、Macro-F1 `0.8171`、Log Loss `0.5663`。

需要区分数据口径：测试集预测来自最终模型流程；本目录中的 collision、状态和 CPT 统计沿用了当前诊断脚本已经生成的 54k 诊断训练子集结果，作为诊断参考，不等同于完整 60k 最终拟合的参数审计。

## 核心结果

| 模块 | 结果 | 解释 |
|---|---:|---|
| Test Accuracy | 0.8199 | 冻结模型官方测试结果 |
| Test Macro-F1 | 0.8171 | 各类别 F1 的平均 |
| Test Log Loss | 0.5663 | 概率质量指标 |
| 训练离散向量唯一数 | 28,429 / 54,000 | 存在大量重复向量 |
| 重复向量样本比例 | 47.35% | 至少两个样本共享完整离散向量 |
| 跨类别 collision 向量 | 1,672 | 同一离散向量包含多个真实类别 |
| 训练集经验 lookup accuracy | 95.64% | 完整离散向量查表，不是 BN 测试准确率上限 |

## Feature Diagnostics

12 个特征中，连续 Sobel 特征的唯一值很多；扫描结构特征状态较少；孔洞相关特征零值比例较高。`hole_count` 和 `largest_hole_bbox_ratio` 的零值比例约为 56.75%，这反映 MNIST 中大量样本没有孔洞，也会使无孔洞状态成为重要分支。零值比例本身不能证明特征无效。

见 `figures/feature_overview.png` 和 `details/feature_statistics.csv`。

## Discretization and Collision

完整离散向量的重复率较高，说明 Q=4 后仍有大量样本落在相同状态组合。跨类别 collision 向量占唯一向量约 5.88%，训练集经验查表准确率约 95.64%。这说明离散表示仍有类别重叠，但 collision 统计不能直接等同于测试错误率；模型还会使用类别先验、CPT 条件概率和 Laplace 平滑。

见 `figures/discretization_overview.png`、`details/state_statistics.csv` 和 `details/collision_summary.csv`。

## CPT Sparsity

D6b 的额外父节点为：`A|Y,H`、`L|Y,H`、`Tu|Y,G`、`Tl|Y,G`、`U|Y,Tu`、`Rv|Y,Hb`。当前统计中理论父配置均有观测样本，但部分节点的子状态计数存在零频率：`A` 的比例最高，约 47.78%；`Tu/Tl` 约 13.75%/15.00%。这些是平滑前计数现象，正式模型使用 alpha=1.0。

这支持“部分 CPT 存在稀疏性风险”，无法单凭该统计断言它造成了具体分类错误。

见 `figures/cpt_sparsity.png` 和 `details/cpt_sparsity.csv`。

## Failure Analysis

测试集最常见的有向错误为：

| 错误 | 数量 | 占真实类别比例 |
|---|---:|---:|
| 2→3 | 177 | 17.15% |
| 3→2 | 169 | 16.73% |
| 5→3 | 114 | 12.78% |
| 3→5 | 98 | 9.70% |
| 5→2 | 75 | 8.41% |
| 2→5 | 69 | 6.69% |

这表明主要错误集中在 `2、3、5` 之间，和前期表示诊断结论一致。当前证据支持这些类别在最终离散表示中仍有重叠；它不足以证明某一条 DAG 边或某个单独特征是错误的直接原因。

见 `figures/failure_analysis.png`、`details/class_metrics.csv` 和 `details/error_pairs.csv`。

## 文件索引

- `summary.csv`：测试集核心指标；
- `details/feature_statistics.csv`：特征统计；
- `details/state_statistics.csv`：离散状态统计；
- `details/collision_summary.csv`：collision 汇总；
- `details/cpt_sparsity.csv`：CPT 稀疏性；
- `details/class_metrics.csv`：类别 Precision/Recall/F1；
- `details/test_confusion.csv`：测试混淆矩阵；
- `details/error_pairs.csv`：有向错误类别对；
- `figures/`：四张综合图。

总体结论：V0.2 的主要收益来自 H04 的特征表示；D6b 在固定 H04 和 Q=4 上进一步改善概率建模。最终模型仍存在 `2/3/5` 的表示重叠和部分 CPT 零频状态，当前诊断支持风险定位，不能提供未经验证的因果归因。
