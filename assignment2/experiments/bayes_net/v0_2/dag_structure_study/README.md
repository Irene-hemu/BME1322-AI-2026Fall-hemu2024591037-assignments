# V0.2-05 DAG 结构对照

固定 H04 的 12 个特征、Q=4、alpha=1.0、54,000 张训练子集和相同三折划分，共评估 17 个预先指定 DAG。未使用验证集/测试集，未进行自动结构搜索或改动课程接口。

`D0_NB` 为无额外特征边基线；其余结构均保留 Y→Fi，并限制每个特征最多一个额外父节点。

## Results and Interpretation

修复后 H04 的 12 特征固定不变，17 个 DAG 比较 0/2/4/6/8 条额外边。代表性 pooled OOF 结果：D0_NB `0.8077/0.8045/0.6791`，D2d `0.8146/0.8110/0.6311`，D4b `0.8156/0.8120/0.6088`，D6b `0.8155/0.8120/0.6048`，D8a `0.8153/0.8118/0.6030`（依次为 Accuracy/Macro-F1/Log Loss）。

D6b 的六条边为 `H→A、H→L、G→Tu、G→Tl、Tu→U、Hb→Rv`。箭头表示概率分解方向，不表示真实因果。CMI 只提供依赖证据，不能自动决定边或保证分类收益。

## Artifact Guide

| 文件 | 内容 |
|---|---|
| `config.json` / `dag_catalog.json` | 特征映射、Q、alpha 和 17 个边集合 |
| `dag_validation.csv` | DAG 合法性检查 |
| `conditional_mi.csv` | 折内 66 对条件互信息 |
| `oof_metrics.csv` / `fold_metrics.csv` | pooled 与逐折指标 |
| `class_metrics.csv` | 各 DAG 各类别指标 |
| `cpt_support.csv` | 特征、父状态和类别支持数 |
| `confusion_*.csv` / `confusion_delta.csv` | 混淆矩阵及错误转移 |
| `cpt_audit.md` | 孔洞状态和参数口径核对 |

复现入口为 `run_dag_structure_study_v0_2_05.py`。历史 `hole_count` 9 状态问题已修复为三状态。

## 固定输入与推断配置

所有 DAG 均使用 H04 的 12 个离散特征：

```text
G=global_horizontal_gradient_share
Tu=upper_horizontal_gradient_share
Tl=lower_horizontal_gradient_share
V=vertical_runs_middle
Ht=horizontal_runs_top
Hb=horizontal_runs_bottom
H=hole_count
A=largest_hole_bbox_ratio
Rh=longest_horizontal_run
Rv=longest_vertical_run
U=upper_lateral_bulge
L=lower_lateral_bulge
```

固定设置：`T=64`、`Q=4` 分位数离散化、`alpha=1.0` Laplace smoothing、54,000 张训练子集、相同三折分层 OOF、seed `2024591037`。`hole_count` 使用修复后的 `0/1/2+` 三状态。

所有结构都包含类别根节点 `Y→Fi`。额外边用于条件概率分解：

\[
\log P(y,F)=\log P(y)+Σ_i\log P(F_i\mid Y, F_{parent(i)}).
\]

每个特征最多一个额外特征父节点；额外边为人工预先指定，未使用自动结构学习。边方向表示概率分解方向，不表达真实因果。

## 17 个 DAG 的完整配置

### 0 条额外边

| DAG | 额外边 |
|---|---|
| D0_NB | 无；即 Feature-NB |

### 2 条额外边

| DAG | 额外边 |
|---|---|
| D2a | `H→A`, `U→L` |
| D2b | `H→A`, `H→L` |
| D2c | `Tu→U`, `Tl→L` |
| D2d | `G→Tu`, `G→Tl` |

### 4 条额外边

| DAG | 额外边 |
|---|---|
| D4a | `H→A`, `Tu→U`, `U→L`, `Ht→Rh` |
| D4b | `H→A`, `H→L`, `G→Tu`, `G→Tl` |
| D4c | `H→A`, `Tu→U`, `Tl→L`, `V→Rv` |
| D4d | `H→A`, `A→L`, `Tu→U`, `Hb→Rv` |
| D4e | `G→Tu`, `Tu→U`, `H→A`, `Ht→Rh` |
| D4f | `H→A`, `L→U`, `U→Tu`, `Ht→Rh` |

### 6 条额外边

| DAG | 额外边 |
|---|---|
| D6a | `H→A`, `G→Tu`, `Tu→U`, `U→L`, `Ht→Rh`, `Hb→Rv` |
| D6b | `H→A`, `H→L`, `G→Tu`, `G→Tl`, `Tu→U`, `Hb→Rv` |
| D6c | `H→A`, `Tu→U`, `Tl→L`, `V→Ht`, `Ht→Rh`, `Hb→Rv` |
| D6d | `H→A`, `A→L`, `G→Tu`, `Tu→U`, `V→Ht`, `Hb→Rv` |

### 8 条额外边

| DAG | 额外边 |
|---|---|
| D8a | `H→A`, `H→L`, `G→Tu`, `G→Tl`, `Tu→U`, `V→Ht`, `Ht→Rh`, `Hb→Rv` |
| D8b | `H→A`, `G→Tu`, `Tu→U`, `U→L`, `L→Tl`, `V→Ht`, `Ht→Rh`, `Hb→Rv` |

## Pooled OOF 结果

| DAG | 边数 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|---:|
| D0_NB | 0 | 0.8077 | 0.8045 | 0.6791 |
| D2d | 2 | 0.8146 | 0.8110 | 0.6311 |
| D4b | 4 | 0.8156 | 0.8120 | 0.6088 |
| D6b | 6 | 0.8155 | 0.8120 | 0.6048 |
| D8a | 8 | 0.8153 | 0.8118 | 0.6030 |

这五个是各边数层级中最有代表性的结构。完整 17 组指标见 `oof_metrics.csv`。

从 D0_NB 到 D8a，Accuracy 只增加约 0.76 个百分点，Log Loss 下降约 0.076。说明额外边主要改善概率质量，较少改变最终 argmax 类别。增加边数后的 Accuracy 不是单调上升。

## 开发验证与最终测试

候选冻结前使用 6,000 张开发验证样本比较候选结构：

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| H04 Feature-NB | 0.8107 | 0.8076 | 0.6595 |
| D2d | 0.8158 | 0.8125 | 0.6238 |
| D4b | 0.8152 | 0.8117 | 0.6038 |
| D6b | 0.8173 | 0.8140 | 0.5985 |
| D8a | 0.8170 | 0.8138 | 0.5925 |

D6b 按开发验证 Macro-F1 冻结。

冻结后使用完整 60,000 张官方训练集重新拟合，并在 10,000 张官方测试集上评价：

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| H04 Feature-NB | 0.8148 | 0.8126 | 0.6272 |
| D2d | 0.8173 | 0.8144 | 0.5931 |
| D4b | 0.8191 | 0.8161 | 0.5707 |
| D6b | 0.8199 | 0.8171 | 0.5663 |
| D8a | 0.8215 | 0.8188 | 0.5642 |

D8a 的测试集结果略高属于冻结后的事后观察，不能据此改选 D6b。测试集只用于最终一次比较，不能作为结构搜索依据。

## 结果解释与限制

D2d 的两条 `G→Tu/G→Tl` 边带来最早的明显收益；D4b 继续改善 Log Loss；D6b 在开发验证 Macro-F1 上胜出；D8a 的概率质量略有改善，但分类指标在 OOF 上没有继续提升。CMI 只说明给定类别后两个特征仍有统计依赖，不能自动决定边方向，也不能保证 Accuracy 提升。

该阶段是在固定 H04 特征上的结构对照，不能证明 H04+D6b 是特征与 DAG 联合搜索下的全局最优。`cpt_support.csv` 和 `cpt_audit.md` 用于检查父状态组合、实际支持数及参数口径。
