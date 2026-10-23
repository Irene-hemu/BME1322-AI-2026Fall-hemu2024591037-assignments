# V0.5 阶段研究报告：手工特征、手工 DAG 与端到端错误分析

## 1. 研究问题与假设

V0.4 冻结模型在官方测试集上为 Accuracy 0.9242、Macro-F1 0.9234。V0.4 的剩余错误已经不在 2↔3：2→3 从 177 降到 35，3→2 从 169 降到 26；主要矛盾变成：

- 3↔5 仍有 133 个测试错误；
- 4/7/8/9 成为新的主要错误族；
- 2→8 仍有 24 个错误。

V0.4 的 12 个节点描述了笔画方向、扫描段数、孔洞数量/面积、四个有符号凸起和腰部宽度，但没有描述：

1. **孔洞在哪里**：`hole_count` 和 `largest_hole_bbox_ratio` 只说明有没有孔、最大孔多大，不说明孔在上半还是下半、靠左还是靠右；
2. **有几个显著孔洞**：阈值噪声会在 2/3/5 内部产生 1 像素“孔洞”，旧的 `hole_count` 把这些噪声也计入；
3. **笔画在哪里结束**：4 有多个自由端点，9 有一条长下尾，7 的端点分布与 4/9 不同；
4. **左右两侧是否连续**：0/6/8 的左侧通常是连续竖笔，3/5/7 的左侧更开放。

V0.5 的假设是：

> 剩余错误主要来自“孔洞位置”“笔画端点”“侧边连续性”的表示缺失。补上这些手工特征，并用完全手工指定的 DAG 建模少量条件依赖，应当降低 3↔5、4↔9 和 8↔9 的错误，同时保持 12 节点、2–5 状态、无自动结构学习的约束。

V0.5 没有使用任何特征搜索或结构搜索。12 个特征、6 条边和 Laplace 平滑都在评估前固定。

## 2. 前四阶段回顾

| 阶段 | 主要结果 | 对 V0.5 的含义 |
|---|---|---|
| V0.1 | 10 个粗粒度特征；Feature-BN D1 OOF 0.4995；85.57% 跨类碰撞 | 表示是主要瓶颈 |
| V0.2 | H04 12 特征 + D6b；官方测试 0.8199 / 0.8171 | 结构特征有效，2/3/5 仍最难 |
| V0.3 | U/L 方向保持 Q4 小幅改善；FI-MDL 在 H04 上 OOF 0.8293 | 离散化有局部收益；U/L 把左右压成一个差值 |
| V0.4 | split-bulge + waist + D6-waist + MDL5；官方测试 0.9242 / 0.9234 | 2/3/5 基本解决，错误转向 3/5 与 4/7/8/9 |

V0.4 的复盘明确指出：继续在旧 43 特征池上做大规模组合搜索容易过拟合 OOF，且剩余错误需要更细的局部拓扑表示。V0.5 因此采用“手工设计特征 + 手工设计 DAG + 固定配置评估”的路线，不做候选集搜索。

## 3. 新特征设计与诊断

### 3.1 新特征

V0.5 新增 18 个候选测量，全部不使用标签，全部相对于前景包围框归一化：

| 族 | 特征 | 定义 |
|---|---|---|
| 孔洞几何 | `significant_hole_count` | 面积 ≥4 像素、不接触图像边界的背景 4 连通分量数 |
| | `hole_area_total_ratio` | 所有显著孔洞面积 / 包围框面积 |
| | `largest_hole_centroid_y` | 最大显著孔洞质心的归一化纵坐标 |
| | `largest_hole_centroid_x` | 最大显著孔洞质心的归一化横坐标 |
| | `largest_hole_aspect` | 最大孔洞外接框高/宽，截断到 4 |
| | `hole_vertical_balance` | (下半孔洞面积 − 上半孔洞面积) / 总孔洞面积 |
| | `upper_loop_flag` | 是否有显著孔洞质心在上半 |
| | `lower_loop_flag` | 是否有显著孔洞质心在下半 |
| 笔画端点 | `skeleton_endpoint_count` | Zhang–Suen 骨架中 8 邻域恰有 1 个邻居的像素数（截断 6） |
| | `endpoint_top_share` | 端点中位于包围框上 1/3 的比例 |
| | `endpoint_bottom_share` | 端点中位于包围框下 1/3 的比例 |
| | `skeleton_junction_count` | 骨架分支点 8 连通簇数（截断 8） |
| | `skeleton_length_ratio` | 骨架像素数 / max(包围框高, 宽) |
| | `endpoint_mean_y` | 端点归一化纵坐标均值 |
| 侧边覆盖 | `top_bar_coverage` | 顶部 1/6 行带中有墨迹的列比例 |
| | `bottom_bar_coverage` | 底部 1/6 行带中有墨迹的列比例 |
| | `left_vertical_coverage` | 左侧 1/6 列带中有墨迹的行比例 |
| | `right_vertical_coverage` | 右侧 1/6 列带中有墨迹的行比例 |

骨架使用 NumPy 实现的 Zhang–Suen 细化，不依赖 scikit-image；孔洞使用 NumPy 4 连通泛洪，与 `scipy.ndimage.label` 在 200 张图上逐图核对，分量面积完全一致。端点定义是骨架像素的 8 邻域和恰为 1。为减少阈值噪声，孔洞只保留面积 ≥4 的分量。

### 3.2 诊断协议

- 固定 54,000 张三折 OOF，种子 `2024591037`；
- 每折只用训练折拟合 FI-MDL（最多 5 状态），在验证折上计算 MI；
- MI 是“每折验证状态上的 MI 加权平均”，不把不同折的状态编号混在一起；
- 单特征 NB 也是每折训练、每折验证；
- 冗余度用连续特征与 V0.4 12 节点的最大绝对 Pearson 相关；
- 错误对 AUC 用连续特征，在 3v5、4v9、7v9、8v9、2v8 上计算。

### 3.3 关键诊断结果

| 特征 | MI (bit) | 单特征 NB Acc | 最大相关 V0.4 节点 | AUC 4v9 | AUC 3v5 |
|---|---:|---:|---|---:|---:|
| `endpoint_bottom_share` | 1.196 | 0.406 | 0.34 (Ht) | 0.054（方向反转，分离度 0.946） | 0.330 |
| `skeleton_endpoint_count` | 1.016 | 0.366 | 0.65 (A) | 0.953 | 0.705 |
| `endpoint_top_share` | 0.990 | 0.383 | 0.38 (A) | 0.902 | 0.235 |
| `largest_hole_centroid_y` | 0.989 | 0.346 | 0.38 (Hb) | 0.893 | 0.486 |
| `left_vertical_coverage` | 0.748 | 0.264 | 0.55 (Ht) | 0.325 | 0.706 |
| `upper_right_slope`（V0.4 候选） | 0.535 | 0.246 | 0.87 (UR) | 0.308 | 0.923 |

解释：

- `endpoint_bottom_share` 对 4 vs 9 的分离度约 0.95：9 的下端比例高，4 的端点分布更分散；
- `largest_hole_centroid_y` 对 4 vs 9 的 AUC 约 0.89：9 的孔洞在上半，4 的孔洞更靠中间；
- `left_vertical_coverage` 对 3 vs 5 的 AUC 约 0.71，`upper_right_slope` 约 0.92，说明 3/5 的剩余差异主要在右上轮廓和左侧连续性。

### 3.4 特征池上界

在同样的三折 OOF、FI-MDL5、无 DAG 边的条件下：

| 池 | 特征数 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|---:|
| V0.4 43 特征池 | 43 | 0.9303 | 0.9298 | 0.5496 |
| V0.5 61 特征池 | 61 | 0.9283 | 0.9276 | 0.9531 |
| 仅 18 个新特征 | 18 | 0.7977 | 0.7965 | 1.6553 |

两个结论：

1. 新特征单独不足以构成模型（0.798），它们是**互补信息**，不是替代表示；
2. 61 特征全 NB 的上界反而低于 43 特征（0.9283 vs 0.9303），因为 NB 会把相关特征重复计数，Log Loss 也从 0.55 恶化到 0.95。V0.5 因此只固定使用 12 个手工设计的互补特征，而不把所有特征塞进 NB。

## 4. 手工 DAG 的语义设计

### 4.1 固定结构

V0.5 的 12 个节点和 6 条边都是手工设计的。DAG 定义在 `src/bayes_net_v0_5.py` 的 `DAG_EDGES`，在评估前固定。没有使用 pgmpy/bnlearn，也没有任何结构搜索。

| 边 | 语义/逻辑解释 |
|---|---|
| `largest_hole_centroid_y → endpoint_bottom_share` | 孔洞位置决定下端点的含义：9 的上环配长下尾，4 的中部小孔配自由下笔。 |
| `upper_left_bulge → waist_ratio` | 3 的左上内凹与 5 的左上轮廓不同，因此中部宽度的期望不同。 |
| `left_vertical_coverage → lower_right_bulge` | 左侧连续笔画（0/6/8）与开放左侧（3/5/7）对右下轮廓的解释不同。 |
| `left_vertical_coverage → horizontal_runs_bottom` | 左侧是否连续会改变底部扫描穿过的前景段数。 |
| `vertical_runs_middle → largest_hole_centroid_y` | 中部竖直连续性决定上半环是否可能闭合。 |
| `waist_ratio → lower_left_bulge` | 3 与 5 的腰部收窄不同，因此左下边界偏移的期望不同。 |

这些边是**概率分解约定**，不是因果断言；方向按“更全局/更上游的测量 → 更局部/更下游的测量”书写，便于解释和 CPT 估计。

### 4.2 CMI 支持性证据

在每折训练数据上计算条件互信息（给定类别后两特征的依赖），三折平均：

| 边 | CMI 均值 (bit) |
|---|---:|
| `largest_hole_centroid_y → endpoint_bottom_share` | 0.1454 |
| `upper_left_bulge → waist_ratio` | 0.0859 |
| `left_vertical_coverage → horizontal_runs_bottom` | 0.0566 |
| `left_vertical_coverage → lower_right_bulge` | 0.0516 |
| `vertical_runs_middle → largest_hole_centroid_y` | 0.0495 |
| `waist_ratio → lower_left_bulge` | 0.0445 |

CMI 只说明“给定类别后仍有依赖”，不决定方向，也不保证分类提升；它不是边的判据，只是对手工语义解释的统计支持。

### 4.3 结构消融

固定同样的 12 个特征，比较无特征边（D0）和六条手工边（D6）：

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| D0 | 0.9246 | — | 0.2978 |
| D6 | **0.9321** | **0.9317** | **0.2396** |

六条边贡献 +0.75 Accuracy 点和 −0.058 Log Loss。结构改善的主要是概率质量，准确率提升较小，这与“表示优先、结构次之”的结论一致。

## 5. 固定配置与 OOF

### 5.1 最终 12 节点

最终手工特征集：

`endpoint_bottom_share`、`vertical_runs_middle`、`endpoint_mean_y`、`left_vertical_coverage`、`waist_ratio`、`lower_right_bulge`、`upper_left_bulge`、`horizontal_runs_bottom`、`upper_horizontal_gradient_share`、`largest_hole_centroid_y`、`upper_right_slope`、`lower_left_bulge`

其中：

- 4 个 V0.5 新特征：`endpoint_bottom_share`、`endpoint_mean_y`、`left_vertical_coverage`、`largest_hole_centroid_y`；
- 7 个 V0.4 节点：V、WR、LR、UL、Hb、Tu、LL；
- 1 个 V0.4 候选池特征：`upper_right_slope`。

### 5.2 离散化与平滑

- FI-MDL 最多 5 状态，切分点只由训练折拟合；
- 12 个连续特征在 60k 上均使用 5 状态；
- Laplace 平滑 alpha=1.0，先验固定；
- 层次 backoff 只作为灵敏度分析，不用于最终模型。

### 5.3 逐折 OOF

| 折 | D6 Acc | D6 Macro-F1 | D6 Log Loss | D0 Acc | D0 Log Loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9316 | 0.9312 | 0.2453 | 0.9243 | 0.2967 |
| 1 | 0.9314 | 0.9309 | 0.2377 | 0.9249 | 0.2983 |
| 2 | 0.9335 | 0.9329 | 0.2359 | 0.9245 | 0.2985 |
| 汇总 | **0.9321** | **0.9317** | **0.2396** | **0.9246** | **0.2978** |

与 V0.4 固定配置 OOF（0.9157 / 0.9149 / 0.2872）相比：Accuracy +1.64 点，Macro-F1 +1.63 点，Log Loss −0.048。McNemar：修对 2,264、改错 1,374，χ²=217.24。

## 6. 官方测试结果与错误分析

### 6.1 总体

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| Pixel-NB | 0.8433 | 0.8416 | 3.1528 |
| V0.4 | 0.9242 | 0.9234 | 0.2459 |
| **V0.5** | **0.9396** | **0.9389** | **0.2051** |

V0.5 相对 V0.4：Accuracy +1.54 点，Macro-F1 +1.55 点，Log Loss 降低 0.041。测试错误从 758 降到 604。

### 6.2 3/5 与 2/3

| 方向 | V0.4 | V0.5 | 变化 |
|---|---:|---:|---:|
| 5→3 | 70 | 40 | −30 |
| 3→5 | 63 | 36 | −27 |
| 2→3 | 35 | 18 | −17 |
| 3→2 | 26 | 10 | −16 |
| 2→5 | 2 | 4 | +2 |
| 5→2 | 7 | 6 | −1 |

3↔5 从 133 降到 76（−43%），2↔3 从 61 降到 28（−54%）。

### 6.3 4/7/8/9 与 6/0

| 方向 | V0.4 | V0.5 | 变化 |
|---|---:|---:|---:|
| 4→9 | 35 | 26 | −9 |
| 9→4 | 25 | 25 | 0 |
| 7→9 | 37 | 35 | −2 |
| 9→7 | 15 | 23 | +8 |
| 8→9 | 26 | 22 | −4 |
| 9→8 | 16 | 6 | −10 |
| 2→8 | 24 | 24 | 0 |
| 8→2 | 12 | 8 | −4 |
| 6→0 | 7 | 22 | +15 |
| 0→6 | 17 | 15 | −2 |

4/9 合计从 60 降到 51，8/9 从 42 降到 28，但 9→7 和 6→0 上升。定性解释：

- 9→7：一些 7 的斜笔弯曲、上右轮廓斜率大，端点分布又接近 9，模型偏向 9；
- 6→0：6 的下环闭合、左侧连续时，`left_vertical_coverage` 和孔洞位置都可能把 6 推向 0；6 的端点本来较少，端点特征提供不了反向证据；
- 2→8 未变：部分 2 在 T=64 下上环几乎闭合，固定特征集没有包含 `significant_hole_count` 或 `bottom_bar_coverage`。

### 6.4 混淆矩阵与每类指标

见 `04_official_test/test_confusion_bn.csv`、`test_class_metrics.csv` 和 `figures/test_confusion_bn.png`。每类 F1 均高于 NB；相对 V0.4，3、5、2、4 提升最大，7 略降。

## 7. CPT 稀疏性与 Laplace

| 指标 | V0.4 | V0.5 |
|---|---:|---:|
| 父条件记录数 | 34 | 36 |
| 零支持类别单元 | 2 | 7 |
| 低支持（<5）类别单元 | 7 | 21 |
| 零子状态单元 | 194 / 1,600 | 280 / 1,800 |

V0.5 的原始稀疏性更高，原因是：

- 12 个节点全部使用 5 状态，而 V0.4 的 `hole_count` 只有 3 状态；
- `left_vertical_coverage` 同时是 `lower_right_bulge` 和 `horizontal_runs_bottom` 的父节点，5×5 父条件使两个子表各有 5 个父状态；
- 新增的端点/孔洞特征在尾部状态样本较少。

最终模型固定使用 Laplace 平滑。层次 backoff（κ=50）作为灵敏度分析：54k OOF 上 alpha1 的 Log Loss 为 0.240385，backoff50 为 0.240461，两者 Accuracy 相同（0.932630）。差异远低于噪声，因此保留更简单的 Laplace，并如实记录原始零计数仍然存在。

## 8. 防过拟合与数据泄露

V0.5 的控制措施：

1. 特征定义不含标签；
2. 所有离散化切分点、CPT 只由训练数据拟合；
3. 12 个特征、6 条边和 Laplace 平滑在评估前固定，没有特征搜索、结构搜索或平滑搜索；
4. 官方测试集只在配置冻结后评估一次；
5. `config.json` 在测试前写入 `frozen_before_official_test`；
6. `main.py` 复现同一配置和结果。

仍需承认的设计偏差：

- 特征和 DAG 是在 V0.4 的 54k 错误分析基础上手工设计的，三折 OOF 是开发估计，不是完全独立的估计；
- 唯一未参与设计循环的估计是官方测试 0.9396；
- 测试 0.9396 与 OOF 0.9321 的差异方向符合“最终模型用 60k 而不是 36k 训练”的预期。

## 9. 复盘：为什么有效

1. **孔洞位置补上了 V0.4 缺失的拓扑信息。** `largest_hole_centroid_y` 把“9 的上环”和“6 的下环”分开，也帮助 4 vs 9。
2. **端点分布补上了“笔画在哪里结束”。** 4 的多个自由端、9 的长下尾、7 的两端分布不同；`endpoint_bottom_share` 是 MI 最高的新特征。
3. **侧边覆盖补上了“左边是否连续”。** `left_vertical_coverage` 直接区分 0/6/8 与 3/5/7，并在最终 DAG 中成为两个子节点的父节点。
4. **右上斜率是 3/5 的低成本补充。** 它在 V0.4 候选池中已有，但未进入 V0.4 最终 12 节点；V0.5 手工特征集把它纳入。
5. **手工 DAG 只建模语义上明确的条件依赖。** 六条边贡献 +0.75 OOF Accuracy 点和 −0.058 Log Loss，没有为了分数增加边。
6. **固定配置避免了对 OOF 的反复搜索。** OOF 0.9321 与测试 0.9396 的差异来自训练集规模，而不是测试集调参。

## 10. 局限与下一步

- **3↔5 仍是最大错误对（76 个测试错误）。** 需要更细的左上/左下轮廓联合表示，或数字自身坐标系。
- **4/7/9 出现回退。** 端点特征帮助 4 vs 9，但让 9→7 增加；可加入上左闭合、下右笔画方向。
- **6/0 回退。** 需要下环位置和顶部闭合特征。
- **2/8 未改善。** 可尝试用 `significant_hole_count` 或 `bottom_bar_coverage` 替换较弱节点，但必须在新一轮开发协议中做。
- **原始 CPT 更稀疏。** 可研究更细的状态合并或分层先验，在不损失 5 状态表示的前提下减少零计数。
- **特征提取仍慢。** 60k 拟合约 3–5 分钟，预测 10k 约 1–2 分钟；连通域、骨架和轮廓循环可以向量化。

## 11. 文件索引

| 路径 | 内容 |
|---|---|
| `01_feature_diagnostics/run_v0_5_01_diagnostics.py` | 61 特征矩阵构建与诊断 |
| `01_feature_diagnostics/feature_diagnostics.csv` | MI、单特征 NB、冗余、错误对 AUC |
| `01_feature_diagnostics/feature_pool_upper_bound.csv` | 43/61/18 特征池上界 |
| `02_dag_semantics/run_v0_5_02_dag_semantics.py` | 固定配置 OOF + 每条边的语义与 CMI 分析 |
| `02_dag_semantics/edge_semantics.csv` | 六条边的语义解释与三折 CMI |
| `02_dag_semantics/summary.json` | 固定特征/DAG、OOF、D0 消融、McNemar |
| `02_dag_semantics/oof_predictions.npz` | 54k 固定配置 OOF 预测 |
| `03_final_model/config.json` | 冻结配置（特征、DAG、离散化、Laplace） |
| `03_final_model/run_v0_5_03a_freeze.py` | 写入冻结配置 |
| `03_final_model/run_v0_5_03b_oof_validate.py` | 固定配置 OOF 与错误分析 |
| `03_final_model/oof_summary.json` | OOF 指标、错误对变化、McNemar |
| `04_official_test/run_v0_5_04_official_test.py` | 冻结后唯一一次官方测试 |
| `04_official_test/test_summary.json` | 测试指标、每类指标、CPT 审计 |
| `04_official_test/final_feature_states.csv` | 60k 拟合的切分点与状态计数 |
| `04_official_test/final_cpt_support.csv` | CPT 支持审计 |
| `visualizations/make_figures.py` | V0.5 DAG 与特征示意图 |

## 12. 结论

V0.5 在遵守课程 6–12 节点、2–5 状态、手工特征、手工 DAG、无自动结构学习约束的前提下，把官方测试 Accuracy 从 V0.4 的 0.9242 提升到 **0.9396**，Macro-F1 从 0.9234 提升到 **0.9389**，Log Loss 从 0.2459 降到 **0.2051**。

主要收益来自表示：

- 孔洞位置 `largest_hole_centroid_y`；
- 笔画端点分布 `endpoint_bottom_share`、`endpoint_mean_y`；
- 左侧连续性 `left_vertical_coverage`；
- 右上轮廓斜率 `upper_right_slope`。

六条手工边在相同特征上再贡献 +0.75 OOF Accuracy 点和 −0.058 Log Loss。剩余错误集中在 3↔5、4/7/9 和 6/0，为下一阶段提供了明确方向。
