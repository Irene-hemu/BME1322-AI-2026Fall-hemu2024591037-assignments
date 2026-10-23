# V0.5：手工特征、手工 DAG 与端到端错误分析

V0.5 是 V0.4 之后的实验阶段。V0.4 把官方测试 Accuracy 从 0.8199 提升到 0.9242，但剩余错误已经转移到 3↔5 和 4/7/8/9。V0.5 的假设是：现有 12 个节点只知道“有没有孔洞、最大孔洞多大”，不知道**孔洞在哪里、有几个显著孔洞、笔画在哪里结束、左右两侧的墨迹是否连续**；补上这些手工特征，并用**手工指定**的 DAG 建模少量条件依赖，应当继续提升泛化。

V0.5 不使用 pgmpy/bnlearn，也不做任何特征搜索或结构搜索。12 个特征、6 条边和 Laplace 平滑在评估前固定。

## 最终模型

- 12 节点：`endpoint_bottom_share`、`vertical_runs_middle`、`endpoint_mean_y`、
  `left_vertical_coverage`、`waist_ratio`、`lower_right_bulge`、`upper_left_bulge`、
  `horizontal_runs_bottom`、`upper_horizontal_gradient_share`、
  `largest_hole_centroid_y`、`upper_right_slope`、`lower_left_bulge`；
- 阈值 T=64；
- FI-MDL 2–5 状态（最终 12 个连续特征均为 5 状态）；
- Laplace 平滑 alpha=1.0（backoff 只作为灵敏度分析，不用于最终模型）；
- 六条手工边：
  `largest_hole_centroid_y → endpoint_bottom_share`、
  `upper_left_bulge → waist_ratio`、
  `left_vertical_coverage → lower_right_bulge`、
  `left_vertical_coverage → horizontal_runs_bottom`、
  `vertical_runs_middle → largest_hole_centroid_y`、
  `waist_ratio → lower_left_bulge`。

每条边的语义解释见 `02_dag_semantics/README.md` 和 `V0_5_stage_report.md`。

## 关键结果

| 模型 / 估计 | 数据 | Accuracy | Macro-F1 | Log Loss |
|---|---|---:|---:|---:|
| Pixel-NB | 官方测试 10k | 0.8433 | 0.8416 | 3.1528 |
| V0.4 冻结配置 | 官方测试 10k | 0.9242 | 0.9234 | 0.2459 |
| V0.5 固定配置 OOF | 54k 三折 | **0.9321** | **0.9317** | **0.2396** |
| V0.5 最终模型 | 官方测试 10k | **0.9396** | **0.9389** | **0.2051** |

固定 12 特征、无特征边（D0）的 OOF 为 0.9246 / 0.2978；六条手工边贡献 +0.75 Accuracy 点和 −0.058 Log Loss。

测试集相对 V0.4：Accuracy +1.54 点，Macro-F1 +1.55 点；测试错误从 758 降到 604。

主要错误变化（V0.4 → V0.5）：

| 方向 | V0.4 | V0.5 | 变化 |
|---|---:|---:|---:|
| 5→3 | 70 | 40 | −30 |
| 3→5 | 63 | 36 | −27 |
| 2→3 | 35 | 18 | −17 |
| 3→2 | 26 | 10 | −16 |
| 4→9 | 35 | 26 | −9 |
| 9→8 | 16 | 6 | −10 |
| 9→7 | 15 | 23 | +8 |
| 6→0 | 7 | 22 | +15 |

## 目录

| 目录 | 内容 |
|---|---|
| `01_feature_diagnostics/` | 61 特征池（43 V0.4 + 18 V0.5）、MI、单特征 NB、冗余、4/9 与 3/5 的 AUC、43/61 池上界 |
| `02_dag_semantics/` | 六条手工边的语义解释、训练折 CMI 支持性证据、固定配置 OOF、D0 消融 |
| `03_final_model/` | 冻结配置、固定配置 OOF、错误分析、提交模块与矩阵管线的一致性检查 |
| `04_official_test/` | 冻结后唯一一次官方测试、混淆矩阵、每类指标、CPT 审计、错误图 |
| `visualizations/` | V0.5 DAG 与特征示意图生成脚本及图片 |

详细研究叙述见 [V0_5_stage_report.md](V0_5_stage_report.md)。课程最终报告见 [report.md](../../../report.md)。

## 复现

```bash
# 1. 候选特征与诊断（若已有缓存矩阵则直接复用）
python experiments/bayes_net/v0_5/01_feature_diagnostics/run_v0_5_01_diagnostics.py

# 2. 固定配置 OOF + 手工 DAG 语义分析（不读取官方测试集）
python experiments/bayes_net/v0_5/02_dag_semantics/run_v0_5_02_dag_semantics.py

# 3. 写入冻结配置
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03a_freeze.py

# 4. 固定配置 OOF 与错误分析
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03b_oof_validate.py

# 5. 冻结后唯一一次官方测试
python experiments/bayes_net/v0_5/04_official_test/run_v0_5_04_official_test.py

# 6. 图与提交复现
python experiments/bayes_net/v0_5/visualizations/make_figures.py
python main.py
```

## 数据与泄露控制

- 开发仍使用固定 54,000 张训练子集的三折 OOF，种子 `2024591037`；
- 特征定义不含标签；
- 12 个特征、6 条边和 Laplace 平滑在评估前固定，没有特征搜索、结构搜索或平滑搜索；
- 官方测试集只在冻结后评估一次；`main.py` 复现同一结果；
- OOF 0.9321 与测试 0.9396 的差异方向符合“最终模型用 60k 而不是 36k 训练”的预期。

## 局限

- 3↔5 仍是最大错误对（76 个测试错误），4/7/9 和 6/0 出现小幅回退；
- 5 状态 + 两个 5 状态父节点使原始 CPT 比 V0.4 更稀疏（7 个零支持类别单元、280/1800 零子状态单元）；Laplace 平滑保留，backoff 只作为灵敏度分析；
- 特征和 DAG 是在 V0.4 的 54k 错误分析基础上手工设计的，OOF 是开发估计；唯一未参与设计循环的估计是官方测试 0.9396。
