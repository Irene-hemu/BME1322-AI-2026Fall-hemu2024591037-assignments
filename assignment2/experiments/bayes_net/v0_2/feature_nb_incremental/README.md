# V0.2-04 增量、替换与上下轮廓形态实验

固定 54,000 张训练子集、相同三折划分、T=64、Q=4 分位数离散化和 Feature-NB（alpha=1.0），共运行 43 组预先确定的对照。未使用验证集/测试集，未修改 DAG 或历史结果。

基线 `E0_S` 的 Macro-F1 为 0.7461；最佳为 `H04`（S 加入上下轮廓外凸评分），Macro-F1 为 0.8043，Accuracy 为 0.8075。该结果仍是 Feature-NB 表示实验结果，不代表最终 BN 结构已确定。

## Design and Results

43 组由 E0 基线、13 组单特征增量、9 组双特征增量、9 组删除/替换、3 组定向重组和 8 组上下形态实验组成。H04 在修复后的结果中使用 12 个特征，Accuracy 0.8077、Macro-F1 0.8045；E0_S 使用 10 个特征，Accuracy 0.7518、Macro-F1 0.7462。上下外凸特征是二维轮廓代理量，不代表真实笔画曲率。

最长横/竖连续段经过 10 像素人工线检查；`hole_count` 后续统一为 `0/1/2+`，并重新运行本阶段。修复前结果不用于最终比较。

## Artifact Guide

| 文件 | 内容 |
|---|---|
| `config.json` | 43 组完整组合、Q=4、T=64 和种子 |
| `experiment_plan.csv` | 每组特征列表和节点数 |
| `oof_metrics.csv` | pooled OOF 指标和类别 Recall |
| `fold_metrics.csv` | 三折指标 |
| `confusion_*.csv` | 各组合混淆矩阵 |
| `confusion_delta.csv` | 相对 E0 的错误转移 |
| `curvature_feature_diagnostics.csv` | 新形态特征的类别分布 |
| `summary.json` | 最佳和基线摘要 |

复现入口为 `run_feature_nb_incremental_v0_2_04.py`。结果支持上下轮廓信息有增益，仍不能证明单一形态量解释全部混淆。

## 完整组合配置

固定基线 `E0_S` 的 10 个字段为：`global_horizontal_gradient_share,upper_horizontal_gradient_share,lower_horizontal_gradient_share,vertical_runs_middle,horizontal_runs_top,horizontal_runs_bottom,hole_count,largest_hole_bbox_ratio,longest_horizontal_run,longest_vertical_run`。所有实验均为 `E0_S` 的增删替换或在其上加特征，使用 `T=64,Q=4,alpha=1.0`。

### A：单特征增量

`A01=+upper_diagonal45_gradient_share`；`A02=+lower_diagonal45_gradient_share`；`A03=+lower_vertical_gradient_share`；`A04=+global_vertical_gradient_share`；`A05=+horizontal_runs_middle`；`A06=+z3x3_12_density`；`A07=+z3x3_23_density`；`A08=+z3x3_32_density`；`A09=+z3x3_22_relative`；`A10=+aspect_ratio`；`A11=+foreground_ratio`；`A12=+bbox_fill`；`A13=+largest_hole_vertical_position`。

### B：双特征增量

`B01=+horizontal_runs_middle+lower_diagonal45_gradient_share`；`B02=+horizontal_runs_middle+z3x3_23_density`；`B03=+z3x3_12_density+z3x3_23_density`；`B04=+z3x3_23_density+z3x3_32_density`；`B05=+upper_diagonal45_gradient_share+lower_diagonal45_gradient_share`；`B06=+lower_vertical_gradient_share+lower_diagonal45_gradient_share`；`B07=+aspect_ratio+foreground_ratio`；`B08=+z3x3_22_relative+lower_diagonal45_gradient_share`；`B09=+largest_hole_vertical_position+horizontal_runs_middle`。

### C：删除/替换

`C01` 删除 global horizontal；`C02` 删除 largest hole bbox；`C03` 删除 longest horizontal；`C04` 删除 hole count；`C05` 用 lower diagonal45 替换 global horizontal；`C06` 用 largest hole vertical position 替换 largest hole bbox；`C07` 用 horizontal runs middle 替换 largest hole bbox；`C08` 用 z3x3_23_density 替换 global horizontal；`C09` 删除 global horizontal 与 largest hole bbox，加入 lower vertical 与 z3x3_23_density。

### D：定向重组

`D01` 去掉 global horizontal、largest hole bbox，加入 upper/lower diagonal45、horizontal runs middle、z3x3_23_density；`D02` 去掉 global horizontal，加入 z3x3_12_density、z3x3_23_density、z3x3_32_density；`D03` 在 E0_S 上加入 global vertical、lower diagonal45、aspect ratio，并移除 largest hole bbox。完整字段顺序以 `experiment_plan.csv` 为准。

### H：上下轮廓形态

`H01=+upper_lateral_bulge`；`H02=+lower_lateral_bulge`；`H03=+bulge_upper_lower_delta`；`H04=+upper_lateral_bulge+lower_lateral_bulge`；`H05=+upper_ink_laterality+lower_ink_laterality`；`H06=+ink_laterality_delta`；`H07=+bulge_upper_lower_delta+horizontal_runs_middle`；`H08=+bulge_upper_lower_delta+upper_ink_laterality+lower_ink_laterality`。这些是二维轮廓代理量，不代表真实笔画曲率。完整 43 组以 `experiment_plan.csv` 和 `config.json` 为准。
