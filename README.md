# BME1322-AI-2026Fall-hemu2024591037-assignments

本仓库用于提交何沐（2024591037）的 BME1322（人工智能）课程作业。

## 提交规则

`main` 分支按“一个作业一个文件夹”组织内容。作业目录使用固定编号命名：

```
assignment0/
assignment1/
assignment2/
```

目录名中的编号对应课程作业编号；目录内保存该作业的代码、报告、实验记录和运行说明。每个作业完成后，为 `main` 上的提交创建对应作业编号的 Git tag，例如 `assignment0`、`assignment1`。tag 指向整个仓库的某次提交，不是单独绑定一个目录；阅读该提交中的对应作业目录即可定位提交材料。

为便于按作业阅读和保留开发历史，每个作业仍可使用独立分支，分支命名规则保持不变：

```
assignment0_subject
```

其中 `assignment0` 替换为作业编号，`subject` 替换为该作业主题。作业分支与 `main` 中对应作业目录的内容保持一致；分支用于开发与历史阅读，`main` 的作业目录和 tag 用于统一提交入口与版本定位。

## Assignment 1：广义五子棋

- [报告](assignment1/report.md)：算法设计、迭代思考、实验结果与贡献。
- [运行说明](assignment1/README.md)：三种模式、参数配置与测试命令。
- [实验依据](assignment1/experiments/final_evidence/README.md)：最终比较与机制分析。

正式 AI 为 `assignment1/gomoku_ai.py`，当前方法记为 F。

## Assignment 2：手写数字分类

- [报告](assignment2/report.md)：从条件独立到结构——朴素贝叶斯与手工设计贝叶斯网络的理论、设计与证据（排版版：[report.pdf](assignment2/report.pdf)）。
- [详细实验总结](assignment2/experiments/experiment_summary.md)：V0.5 手工特征与手工 DAG 的实验记录、消融与协议。
- [运行说明](assignment2/main.py)：训练与评估入口。
- [V0.4 实验记录](assignment2/experiments/bayes_net/v0_4/README.md)：上下开口方向特征、MDL 离散化与 DAG 迭代。
- [V0.5 实验记录](assignment2/experiments/bayes_net/v0_5/README.md)：孔洞几何、笔画端点、嵌套 OOF 选择与 backoff 平滑。

正式模型为 `assignment2/naive_bayes.py` 和 `assignment2/bayes_net.py`（V0.5）。官方测试结果：Pixel-NB Accuracy 0.8433 / Macro-F1 0.8416；V0.4 BN Accuracy 0.9242 / Macro-F1 0.9234；V0.5 BN Accuracy 0.9396 / Macro-F1 0.9389。

