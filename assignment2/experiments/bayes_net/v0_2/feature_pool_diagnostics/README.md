# V0.2-02 候选特征池统计诊断

本轮使用固定 54,000 张训练子集，未使用验证集或测试集；未训练 Feature-NB/BN、未修改 DAG、未搜索最终特征组合。

已完成 55 个候选标量的确定性提取、有限人工图单元检查、总体统计、类别互信息参考、Spearman 冗余、T64/T128 稳定性和三折分位数离散化参考。

监督离散化部分当前保存的是折内训练分位数参考及未参与拟合折上的信息量，尚未执行完整的递归信息增益切分；因此不能据此选择最终 Q 或切分点。

## Feature Families and Protocol

候选池包含空间 27、几何 5、Sobel 方向 12、拓扑 3、扫描结构 8 个标量。二值特征使用 T=64；Sobel 使用原始灰度图，边界模式为 `reflect`。固定训练子集为 54,000 张，未使用验证集或测试集。

## Artifact Guide

| 文件 | 内容 | 用途 |
|---|---|---|
| `config.json` | 阈值、Sobel 规则、种子和候选规模 | 核对协议 |
| `feature_catalog.md` | 55 个候选的定义和扫描位置 | 解释字段 |
| `feature_statistics.csv` | 总体分布和 Q3 MI 参考 | 单特征诊断 |
| `feature_redundancy.csv` | 高绝对 Spearman 特征对 | 冗余检查 |
| `feature_stability.csv` | T64/T128 对照 | 稳定性检查 |
| `discretization_diagnostics.csv` | 折内分位数参考及信息量 | 离散化参考 |
| `feature_matrix.npz` | `sample_index`、`labels`、`feature_names`、`values` | 后续实验输入 |
| `summary.json` | 规模、单元测试和主要摘要 | 快速核对 |

`feature_matrix.npz` 的每行对应 `sample_index` 中的原始训练集位置，列顺序由 `feature_names` 给出；它不包含原始图像。复现入口为 `run_feature_pool_diagnostics_v0_2_02.py`。

## Interpretation and Limitation

单特征互信息和相关性只能描述候选特征的边际关系，不能直接证明哪个组合分类最好。高相关特征可能仍有互补作用；拓扑和方向摘要也可能受阈值及固定坐标影响。该阶段为 V0.2-03 的有限 Feature-NB 组合提供候选池，没有选择最终 12 个节点。
