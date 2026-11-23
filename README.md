# BME1322-AI-2026Fall-hemu2024591037-assignments

本仓库用于提交何沐（2024591037）的 BME1322（人工智能）课程作业。

## 提交规则

`main` 分支按“一个作业一个文件夹”组织内容。作业目录使用固定编号命名：

```
assignment0/
assignment1/
assignment2/
assignment3/
assignment4/
```

目录名中的编号对应课程作业编号；目录内保存该作业的代码、报告、实验记录和运行说明。每个作业完成后，为 `main` 上的提交创建对应作业编号的 Git tag，例如 `assignment0`、`assignment1`。tag 指向整个仓库的某次提交，不是单独绑定一个目录；阅读该提交中的对应作业目录即可定位提交材料。

为便于按作业阅读和保留开发历史，每个作业仍可使用独立分支，分支命名规则保持不变：

```
assignment0_subject
```

其中 `assignment0` 替换为作业编号，`subject` 替换为该作业主题。作业分支只保留对应作业的目录，不包含其他作业内容；`main` 保留全部作业目录，作为统一提交入口与版本定位。分支用于开发与历史阅读。

## Assignment 1：广义五子棋

- [报告](assignment1/report.md)：算法设计、迭代思考、实验结果与贡献。
- [运行说明](assignment1/README.md)：三种模式、参数配置与测试命令。
- [实验依据](assignment1/experiments/final_evidence/README.md)：最终比较与机制分析。

正式 AI 为 `assignment1/gomoku_ai.py`，当前方法记为 F。

## Assignment 2：手写数字分类

- [报告](assignment2/report.md)：从条件独立到结构——朴素贝叶斯与手工设计贝叶斯网络的理论、设计与证据（[report.pdf](assignment2/report.pdf)）。
- [实验总结](assignment2/experiments/experiment_summary.md)：全部实验（朴素贝叶斯轨道与 V0.1–V0.5 网络轨道）的总梳理。
- [运行说明](assignment2/main.py)：训练与评估入口。
- [全部实验记录](assignment2/experiments/)：V0.1–V0.5 各阶段的配置、结果与图像。

正式模型为 `assignment2/naive_bayes.py` 和 `assignment2/bayes_net.py`（V0.5）。官方测试结果：Pixel-NB Accuracy 0.8433 / Macro-F1 0.8416；V0.4 BN Accuracy 0.9242 / Macro-F1 0.9234；V0.5 BN Accuracy 0.9396 / Macro-F1 0.9389。

## Assignment 3：血糖调控智能体

- [报告](assignment3/report.md)：从经验估计模型再规划与直接 Q-Learning 两条路线的实现、实验与对比分析。
- [简答](assignment3/analysis.md)：稀疏访问敏感性与两条路线策略不一致的原因。
- [实验入口](assignment3/main.py)：从仓库根目录运行 `python assignment3/main.py`，复现实验结果与六幅图。
- [结果数据](assignment3/results.json)：局部筛选实验、评估指标与动作价值间隔的完整记录。

正式实现为 `assignment3/model_based.py` 与 `assignment3/q_learning.py`。主实验使用 2,000 回合统一数据预算：两条路线的 500 回合评估回报均为 88.770，B3 比例 0.636，B1 终止率 0.008，八个非终止状态的策略一致率为 100%。

## Assignment 4：医学数据分类与回归

- [报告](assignment4/report.md)：SVM 双核、回归树与岭回归的参数扫描、机制分析和消融实验。
- [讨论题](assignment4/analysis.md)：核函数选择、分类与回归的联系及阈值比较。
- [运行说明](assignment4/README.md)：课程数据放置方式及一键运行命令。
- [结果数据](assignment4/results/)与[图片](assignment4/figures/)：固定五折统计、折外预测及报告图表。

分类选择线性 SVM（AUC 0.9112），回归选择岭回归（R² 0.5243）；课程原始数据与本地写作材料不随作业提交。

