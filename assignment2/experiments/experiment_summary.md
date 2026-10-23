# 实验总结：从朴素贝叶斯到手工贝叶斯网络

本文件是 Assignment 2 全部实验的总索引与总结：先建立朴素贝叶斯基线，再沿 V0.1–V0.5 五个阶段迭代手工贝叶斯网络。每个实验的配置、结果与图像在各自目录中保存；本文件只梳理研究问题、结论与入口。课程报告见根目录 [`report.md`](../report.md)，其中引用的每一个数字都来自下述实验记录。

## 共同协议

- 数据：官方 MNIST（60,000 训练 / 10,000 测试）。开发阶段固定使用 54,000/6,000 分层划分（种子 `2024591037`，索引在 `assignment2-data/.../splits/`，协议见 [`bayes_net/split_config.json`](bayes_net/split_config.json)）。
- OOF：开发比较在 54,000 张训练子集内部做三折外预测；每个 OOF 样本的离散化切分点与 CPT 只由另外两折拟合。
- 冻结：特征、DAG 与平滑在官方测试评估前固定；官方测试集只在最终配置上评估一次。

## 两条轨道与最终结果

| 模型 | 协议 | Accuracy | Macro-F1 | Log Loss | 记录位置 |
|---|---|---:|---:|---:|---|
| 像素朴素贝叶斯（提交配置 T=128, α=1.0） | 官方测试 | 0.8433 | 0.8416 | 3.1528 | `main.py` / `figures/main_results.json` |
| 像素朴素贝叶斯（网格最优点 T=64, α=0.01） | 官方测试 | 0.8445 | — | — | [`naive_bayes/final/`](naive_bayes/final/) |
| 手工贝叶斯网络 V0.5（最终提交） | 三折 OOF | 0.9321 | 0.9317 | 0.2396 | [`bayes_net/v0_5/03_final_model/`](bayes_net/v0_5/03_final_model/) |
| 手工贝叶斯网络 V0.5（最终提交） | 官方测试 | **0.9396** | **0.9389** | **0.2051** | [`bayes_net/v0_5/04_official_test/`](bayes_net/v0_5/04_official_test/) |

最终模型相对像素 NB：准确率 +9.63 个百分点、宏平均 F1 +9.73、对数损失降为原来的 1/15.4。在同一组 12 特征上，六条语义边把 OOF 准确率从 0.9246 提到 0.9321、对数损失从 0.2978 降到 0.2396。

## 朴素贝叶斯轨道

- [`naive_bayes/threshold_comparison/`](naive_bayes/threshold_comparison/)、[`naive_bayes/alpha_comparison/`](naive_bayes/alpha_comparison/)、[`naive_bayes/validation_grid_search/`](naive_bayes/validation_grid_search/)：二值化阈值与 Laplace α 的敏感性及网格搜索；最优点 T=64、α=0.01 仅比提交配置高一张验证图像。
- [`naive_bayes/final/`](naive_bayes/final/)：官方测试评估（上表 0.8445 一行）。
- 结论：像素 NB 的 argmax 可用，但对数损失 3.1528 表明校准很差；条件独立假设在准确率与校准两方面的代价由课程报告第 2 节量化。

## 贝叶斯网络轨道（V0.1 → V0.5）

| 阶段 | 研究问题 | 代表结果 | 阶段目录 |
|---|---|---|---|
| V0.1 | 哪些手工特征互补；少量依赖边能否改善概率建模；失败来自表示还是结构 | 十特征 BN（D1）OOF 0.4995，同协议 Pixel-NB 0.8353；85.57% 错误样本存在跨类碰撞——瓶颈在表示 | [`bayes_net/v0_1/`](bayes_net/v0_1/) |
| V0.2 | 扩充候选特征、引入结构特征与人工 DAG | 冻结 D6b 官方测试 0.8199 / 0.8171 / 0.5663，超过同特征 Feature-NB，仍低于 Pixel-NB | [`bayes_net/v0_2/`](bayes_net/v0_2/) |
| V0.3 | U/L 轮廓的实际几何含义；离散化应如何选 | MDL 离散化把同特征 OOF Accuracy 从 0.8155 提到 0.8293 | [`bayes_net/v0_3/`](bayes_net/v0_3/) |
| V0.4 | U/L 合并左右边界偏差导致 2/3/5 开口方向抵消 → 拆分带符号凸起 + 腰部 | D6-waist 官方测试 0.9242 / 0.9234 / 0.2459；2↔3、2↔5 错误大幅下降 | [`bayes_net/v0_4/`](bayes_net/v0_4/) |
| V0.5 | 剩余错误集中在 4/7/8/9 局部拓扑 → 孔洞位置、笔画端点、左侧覆盖、右上斜率，加六条语义边 | OOF 0.9321 / 0.2396；官方测试 0.9396 / 0.9389 / 0.2051；3↔5 从 133 降到 76 | [`bayes_net/v0_5/`](bayes_net/v0_5/) |

各阶段的逐实验导航、配置与结论见 [`bayes_net/README.md`](bayes_net/README.md)。V0.5 的最终模型构成、六条边的语义依据与官方测试细节见 [`bayes_net/v0_5/experiment_summary.md`](bayes_net/v0_5/experiment_summary.md)。

## 复现入口

```bash
# 训练并评估两个模型，生成图表与 figures/main_results.json
python main.py

# V0.5 各阶段（详见 bayes_net/v0_5/ 各目录 README）
python experiments/bayes_net/v0_5/01_feature_diagnostics/run_v0_5_01_diagnostics.py
python experiments/bayes_net/v0_5/02_dag_semantics/run_v0_5_02_dag_semantics.py
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03a_freeze.py
python experiments/bayes_net/v0_5/03_final_model/run_v0_5_03b_oof_validate.py
python experiments/bayes_net/v0_5/04_official_test/run_v0_5_04_official_test.py

# 测试
python -m unittest discover -s tests -v
```

原始 MNIST 仅从 `assignment2-data/` 本地读取，不随仓库分发。
